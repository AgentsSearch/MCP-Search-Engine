import os, asyncio
import numpy as np

from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.callbacks import BaseCallbackHandler


SERVERS = [
    {"name": "time_mcp", "description": "An MCP server for time loading", "link": "http://127.0.0.1:9000/mcp"},
    {"name": "math_mcp", "description": "An MCP server for math calculations", "link": "http://127.0.0.1:8000/mcp"},

    # add more:
    # {"name": "...", "description": "...", "link": "http://127.0.0.1:9000/mcp"},
]


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class ToolCallTracker(BaseCallbackHandler):
    def __init__(self):
        self.calls = []

    def on_tool_start(self, serialized, input_str=None, **kwargs):
        name = serialized.get("name") or "unknown_tool"
        self.calls.append({"tool": name, "input": input_str})


async def main():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model = os.getenv("OLLAMA_MODEL", "llama3.1")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    eval_model = os.getenv("OLLAMA_EVAL_MODEL", chat_model)

    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0)
    evaluator = ChatOllama(model=eval_model, base_url=base_url, temperature=0)

    embedder = OllamaEmbeddings(model=embed_model, base_url=base_url)

    # pre-embed server descriptions once
    server_desc = [s["description"] for s in SERVERS]
    server_vecs = embedder.embed_documents(server_desc)

    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        q_vec = embedder.embed_query(q)
        sims = [cosine(q_vec, v) for v in server_vecs]
        best_i = int(np.argmax(sims))
        best = SERVERS[best_i]

        print(f"\n[router] selected={best['name']} sim={sims[best_i]:.3f} link={best['link']}")

        client = MultiServerMCPClient(
            {"selected": {"transport": "http", "url": best["link"]}}
        )
        tools = await client.get_tools()

        agent = create_agent(llm, tools)

        tracker = ToolCallTracker()
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": q}]},
            config={"callbacks": [tracker]},
        )

        if isinstance(result, dict) and result.get("messages"):
            last = result["messages"][-1]
            answer = getattr(last, "content", None) or last.get("content", "")
        else:
            answer = str(result)

        # evaluator scores 0..1
        judge_prompt = (
            "Score the assistant answer from 0 to 1 for usefulness and correctness for the user request. "
            "Return ONLY a number between 0 and 1.\n\n"
            f"User request:\n{q}\n\nAssistant answer:\n{answer}\n"
        )
        score_text = (await evaluator.ainvoke(judge_prompt)).content.strip()

        try:
            score = float(score_text)
            score = max(0.0, min(1.0, score))
        except:
            score = 0.0

        print("\nAssistant:", answer)
        print(f"\n[evaluator] score={score:.2f}")
        print(f"[tools] called={tracker.calls}")


if __name__ == "__main__":
    asyncio.run(main())
