import os, asyncio, time, json
import numpy as np
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.callbacks import BaseCallbackHandler

from agents_index import SERVERS
from eval_store import (
    init_db, get_embedding, put_embedding,
    get_run, put_run, get_belief, update_belief
)


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def sim01(sim: float) -> float:
    return (sim + 1.0) / 2.0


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
    total_time = sum(float(c.get("duration_s", 0.0)) for c in calls)
    return {
        "tool_calls": len(calls),
        "tools": [c.get("tool") for c in calls],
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
    reason: str

class TraceJudge(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str


async def judge_output(evaluator: ChatOllama, query: str, answer: str) -> OutputJudge:
    prompt = (
        "Score the assistant answer from 0 to 1 for usefulness and correctness.\n"
        "Return JSON: {\"score\": <0..1>, \"reason\": \"...\"}\n\n"
        f"User request:\n{query}\n\nAnswer:\n{answer}\n"
    )
    return await evaluator.with_structured_output(OutputJudge).ainvoke(prompt)


async def judge_trace(evaluator: ChatOllama, query: str, answer: str, trace: dict) -> TraceJudge:
    prompt = (
        "Score tool usage from 0 to 1.\n"
        "Higher is better: relevant tools, minimal calls, no irrelevant tools, reasonable speed.\n"
        "Return JSON: {\"score\": <0..1>, \"reason\": \"...\"}\n\n"
        f"User request:\n{query}\n\nAnswer:\n{answer}\n\nTrace:\n{json.dumps(trace, ensure_ascii=False)}\n"
    )
    return await evaluator.with_structured_output(TraceJudge).ainvoke(prompt)


def cached_embed(embedder: OllamaEmbeddings, kind: str, key: str, model: str) -> list[float]:
    v = get_embedding(kind, key, model)
    if v is None:
        v = embedder.embed_query(key) if kind == "query" else embedder.embed_query(key)
        put_embedding(kind, key, model, v)
    return v


async def run_agent(llm: ChatOllama, server: dict, query: str):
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


async def eval_server(llm: ChatOllama, evaluator: ChatOllama, q: str, s: dict, chat_model: str, eval_model: str):
    cached = get_run(q, s["id"], chat_model, eval_model)
    if cached:
        return {
            "server": s,
            "answer": cached["answer"],
            "trace": cached["trace"],
            "output_score": float(cached["output_score"]),
            "trace_score": float(cached["trace_score"]),
            "output_reason": cached["output_reason"],
            "trace_reason": cached["trace_reason"],
            "tools_available": None,
            "cached": True,
        }

    answer, trace, toolnames = await run_agent(llm, s, q)
    out_j = await judge_output(evaluator, q, answer)
    trc_j = await judge_trace(evaluator, q, answer, trace)

    rec = {
        "answer": answer,
        "trace": trace,
        "output_score": float(out_j.score),
        "trace_score": float(trc_j.score),
        "output_reason": out_j.reason,
        "trace_reason": trc_j.reason,
        "tool_calls": int(trace["tool_calls"]),
    }
    put_run(q, s["id"], chat_model, eval_model, rec)
    update_belief(s["id"], (rec["output_score"] + rec["trace_score"]) / 2)

    return {
        "server": s,
        "answer": answer,
        "trace": trace,
        "output_score": rec["output_score"],
        "trace_score": rec["trace_score"],
        "output_reason": rec["output_reason"],
        "trace_reason": rec["trace_reason"],
        "tools_available": toolnames,
        "cached": False,
    }


async def main():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model = os.getenv("OLLAMA_MODEL", "llama3.1")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    eval_model = os.getenv("OLLAMA_EVAL_MODEL", chat_model)

    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0)
    evaluator = ChatOllama(model=eval_model, base_url=base_url, temperature=0)
    embedder = OllamaEmbeddings(model=embed_model, base_url=base_url)

    # cache desc embeddings by server_id
    desc_vecs = []
    for s in SERVERS:
        v = get_embedding("server_desc", s["id"], embed_model)
        if v is None:
            v = embedder.embed_query(s["description"])
            put_embedding("server_desc", s["id"], embed_model, v)
        desc_vecs.append(v)

    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        q_vec = get_embedding("query", q, embed_model)
        if q_vec is None:
            q_vec = embedder.embed_query(q)
            put_embedding("query", q, embed_model, q_vec)

        emb_scores = [cosine(q_vec, v) for v in desc_vecs]
        emb_rank = sorted([(SERVERS[i], emb_scores[i]) for i in range(len(SERVERS))], key=lambda x: x[1], reverse=True)

        print("\n=== 1) Embedding ranking ===")
        for s, sc in emb_rank:
            print(f"- {s['id']}: sim={sc:.3f}")

        print("\n=== 1b) Embedding + belief ===")
        combo_rank = []
        for i, s in enumerate(SERVERS):
            _, prior = get_belief(s["id"])
            combo = 0.7 * sim01(emb_scores[i]) + 0.3 * prior
            combo_rank.append((s, emb_scores[i], prior, combo))
        for s, sim, prior, combo in sorted(combo_rank, key=lambda x: x[3], reverse=True):
            print(f"- {s['id']}: combo={combo:.3f} sim={sim:.3f} prior={prior:.2f}")

        print("\n=== Running all agents ===")
        results = []
        for s in SERVERS:
            try:
                r = await eval_server(llm, evaluator, q, s, chat_model, eval_model)
                results.append(r)
                print(f"- {s['id']}: out={r['output_score']:.2f} trace={r['trace_score']:.2f} calls={r['trace']['tool_calls']} {'(CACHED)' if r['cached'] else ''}")
            except Exception as e:
                results.append({"server": s, "error": str(e)})
                print(f"- {s['id']}: ERROR {e}")

        scored = [r for r in results if "error" not in r]

        print("\n=== 2) Rank by output judge ===")
        for r in sorted(scored, key=lambda x: x["output_score"], reverse=True):
            print(f"- {r['server']['id']}: {r['output_score']:.2f} | {r['output_reason'][:120]}")

        print("\n=== 3) Rank by trace judge ===")
        for r in sorted(scored, key=lambda x: x["trace_score"], reverse=True):
            print(f"- {r['server']['id']}: {r['trace_score']:.2f} calls={r['trace']['tool_calls']} | {r['trace_reason'][:120]}")

        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("\nSaved results.json")


if __name__ == "__main__":
    init_db()
    asyncio.run(main())