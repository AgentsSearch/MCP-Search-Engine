# mcp_text_tools.py
import re
from mcp.server.fastmcp import FastMCP
from mcp_server_base import serve

mcp = FastMCP("text_tools")

@mcp.tool()
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())

@mcp.tool()
def keywords(text: str, k: int = 8) -> list[str]:
    """Extract naive keywords (top-k frequent non-trivial tokens)."""
    tokens = re.findall(r"[A-Za-z][A-Za-z']+", text.lower())
    stop = {"the","a","an","and","or","but","to","of","in","on","for","with","as","is","are","was","were","be","been","it","that","this","at","by","from"}
    freq = {}
    for t in tokens:
        if t in stop or len(t) < 3:
            continue
        freq[t] = freq.get(t, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:k]]

@mcp.tool()
def clean_whitespace(text: str) -> str:
    """Collapse whitespace and trim."""
    return re.sub(r"\s+", " ", text).strip()

if __name__ == "__main__":
    serve(mcp, default_port=9100)