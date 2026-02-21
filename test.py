# hey_llm_ollama.py
import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


# If your Ollama host is remote, set OLLAMA_BASE_URL like:
# export OLLAMA_BASE_URL="http://localhost:11434"
base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "llama3.1"),
    base_url=base_url,
    temperature=0.2,
)

messages = [
    SystemMessage(content="Reply briefly and friendly."),
    HumanMessage(content="hey llm"),
]

resp = llm.invoke(messages)
print(resp.content)


