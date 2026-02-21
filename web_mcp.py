# mcp_web_tools.py
import httpx
from mcp.server.fastmcp import FastMCP
from mcp_server_base import serve

mcp = FastMCP("web_tools")

@mcp.tool()
def fetch_text(url: str, max_chars: int = 4000) -> str:
    """
    Fetch a URL and return response text (truncated).
    Only http/https allowed. Small timeout.
    """
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("Only http/https URLs are allowed.")
    with httpx.Client(timeout=8.0, follow_redirects=True) as client:
        r = client.get(url, headers={"User-Agent": "mcp-web-tools/1.0"})
        r.raise_for_status()
        return r.text[:max_chars]

if __name__ == "__main__":
    serve(mcp, default_port=9200)