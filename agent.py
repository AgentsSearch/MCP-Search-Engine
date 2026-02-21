# ollama_agent_with_mcp.py
import os
import asyncio
import langchain

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
langchain.debug = True

from langchain_core.callbacks import StdOutCallbackHandler
from langchain_core.runnables import RunnableConfig


#  link = getlink (from the vector)
async def main():
    # --- Ollama model ---
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name = os.getenv("OLLAMA_MODEL", "llama3.1")

    llm = ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=0.2,
    )

    client = MultiServerMCPClient(
        {
            "simple_tools": {
                "transport": "http",
                "url": "http://127.0.0.1:8000/mcp",
            }
        }
    )
    tools = await client.get_tools()
    print("Loaded tools:", [t.name for t in tools])


    # Create agent that can decide when to call MCP tools
    agent = create_agent(llm, tools)

    # simple chat loop with history
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
            "Always prefer tool usage when possible."
            ),
        }
    ]

    try:
        while True:
            user_text = input("\nYou: ").strip()
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break

            messages.append({"role": "user", "content": user_text})

            config = RunnableConfig(callbacks=[StdOutCallbackHandler()])
            result = await agent.ainvoke({"messages": messages}, config=config)

            # Most create_agent executors return {"messages": [...]}.
            if isinstance(result, dict) and "messages" in result and result["messages"]:
                last = result["messages"][-1]
                assistant_text = getattr(last, "content", None) or last.get("content", "")
            else:
                assistant_text = str(result)

            print("\nAssistant:", assistant_text)
            messages.append({"role": "assistant", "content": assistant_text})

    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
