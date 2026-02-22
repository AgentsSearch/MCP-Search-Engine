import os, asyncio, time, json
import numpy as np
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.callbacks import BaseCallbackHandler

from agents_index import SERVERS


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class TraceTracker(BaseCallbackHandler):
    def __init__(self):
        self.calls = []
        self._t0 = {}

    def on_tool_start(self, serialized, input_str=None, run_id=None, **kwargs):
        name = serialized.get("name") or "unknown_tool"
        rid = str(run_id) if run_id is not None else f"{name}:{len(self.calls)}"
        self._t0[rid] = time.time()
        self.calls.append({"tool": name, "input": input_str, "run_id": rid})

    def on_tool_end(self, output, run_id=None, **kwargs):
        rid = str(run_id) if run_id is not None else None
        if not rid:
            return
        dt = time.time() - self._t0.get(rid, time.time())
        for c in reversed(self.calls):
            if c.get("run_id") == rid:
                c["duration_s"] = round(dt, 3)
                break


def extract_answer(result) -> str:
    if isinstance(result, dict) and result.get("messages"):
        last = result["messages"][-1]
        return getattr(last, "content", None) or last.get("content", "") or ""
    return str(result)


def summarize_trace(calls: list[dict]) -> dict:
    total = len(calls)
    tools = [c.get("tool") for c in calls]
    total_time = sum(float(c.get("duration_s", 0.0)) for c in calls)
    return {
        "tool_calls": total,
        "tools": tools,
        "total_tool_time_s": round(total_time, 3),
        "calls": [
            {
                "tool": c.get("tool"),
                "duration_s": c.get("duration_s", None),
                "input_preview": (c.get("input") or "")[:200],
            }
            for c in calls[:20]
        ],
    }


class OutputJudge(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(...)

class TraceJudge(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(...)


async def judge_output(evaluator: ChatOllama, query: str, answer: str) -> OutputJudge:
    prompt = (
        "You are grading an agent response.\n"
        "Score from 0 to 1 for usefulness and correctness for the user request.\n"
        "Return JSON: {\"score\": <0..1>, \"reason\": \"...\"}\n\n"
        f"User request:\n{query}\n\nAnswer:\n{answer}\n"
    )
    structured = evaluator.with_structured_output(OutputJudge)
    return await structured.ainvoke(prompt)

async def judge_trace(evaluator: ChatOllama, query: str, answer: str, trace_summary: dict) -> TraceJudge:
    prompt = (
        "You are grading tool usage efficiency for an agent.\n"
        "Score from 0 to 1. Higher is better.\n"
        "Consider: used tools only when helpful, minimal calls, no irrelevant tools, reasonable speed.\n"
        "Return JSON: {\"score\": <0..1>, \"reason\": \"...\"}\n\n"
        f"User request:\n{query}\n\nAnswer:\n{answer}\n\nTool trace summary:\n{json.dumps(trace_summary, ensure_ascii=False)}\n"
    )
    structured = evaluator.with_structured_output(TraceJudge)
    return await structured.ainvoke(prompt)


async def run_on_server(llm: ChatOllama, server: dict, query: str):
    client = MultiServerMCPClient({"selected": {"transport": "http", "url": server["link"]}})
    tools = await client.get_tools()
    agent = create_agent(llm, tools)

    tracker = TraceTracker()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"callbacks": [tracker]},
    )
    answer = extract_answer(result)
    trace = summarize_trace(tracker.calls)
    return answer, trace, [t.name for t in tools]


async def main():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model = os.getenv("OLLAMA_MODEL", "llama3.1")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    eval_model = os.getenv("OLLAMA_EVAL_MODEL", chat_model)

    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0)
    evaluator = ChatOllama(model=eval_model, base_url=base_url, temperature=0)
    embedder = OllamaEmbeddings(model=embed_model, base_url=base_url)

    desc_texts = [s["description"] for s in SERVERS]
    desc_vecs = embedder.embed_documents(desc_texts)

    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        # 1) embedding ranking
        q_vec = embedder.embed_query(q)
        emb_scores = [cosine(q_vec, v) for v in desc_vecs]
        emb_rank = sorted(
            [(SERVERS[i], emb_scores[i]) for i in range(len(SERVERS))],
            key=lambda x: x[1],
            reverse=True,
        )

        print("\n=== 1) Embedding ranking (description match) ===")
        for s, sc in emb_rank:
            print(f"- {s['id']}: sim={sc:.3f}  ({s['link']})")

        # 2) execute ALL servers, then judge output + judge trace
        print("\n=== Running ALL agents (this may take a bit) ===")
        results = []
        for s in SERVERS:
            try:
                answer, trace, toolnames = await run_on_server(llm, s, q)
                out_j = await judge_output(evaluator, q, answer)
                trc_j = await judge_trace(evaluator, q, answer, trace)
                results.append(
                    {
                        "server": s,
                        "answer": answer,
                        "tools_available": toolnames,
                        "trace": trace,
                        "output_score": float(out_j.score),
                        "output_reason": out_j.reason,
                        "trace_score": float(trc_j.score),
                        "trace_reason": trc_j.reason,
                    }
                )
                print(f"- {s['id']}: output={out_j.score:.2f} trace={trc_j.score:.2f} tool_calls={trace['tool_calls']}")
            except Exception as e:
                results.append({"server": s, "error": str(e)})
                print(f"- {s['id']}: ERROR {e}")

        scored = [r for r in results if "error" not in r]

        # 2) ranking by judged final output
        print("\n=== 2) Rank by LLM-judge (final output) ===")
        for r in sorted(scored, key=lambda x: x["output_score"], reverse=True):
            s = r["server"]
            print(f"- {s['id']}: {r['output_score']:.2f}  | {r['output_reason'][:120]}")

        # 3) ranking by judged tool usage/efficiency
        print("\n=== 3) Rank by LLM-judge (tool usage / efficiency) ===")
        for r in sorted(scored, key=lambda x: x["trace_score"], reverse=True):
            s = r["server"]
            print(f"- {s['id']}: {r['trace_score']:.2f}  calls={r['trace']['tool_calls']}  | {r['trace_reason'][:120]}")

        # Show best combined (optional quick view)
        print("\n=== Best combined (avg of output+trace) ===")
        for r in sorted(scored, key=lambda x: (x["output_score"] + x["trace_score"]) / 2, reverse=True):
            s = r["server"]
            avg = (r["output_score"] + r["trace_score"]) / 2
            print(f"- {s['id']}: avg={avg:.2f} (out={r['output_score']:.2f}, trace={r['trace_score']:.2f})")
            break

        # If you want, dump the raw run record for later analysis
        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("\nSaved last_run.json")


if __name__ == "__main__":
    asyncio.run(main())