# mcp_http_server.py
from datetime import datetime, timezone
import random
import math
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("TimeTools")

@mcp.tool()
def now_utc() -> str:
    """Current UTC time."""
    return datetime.now(timezone.utc).isoformat()


# ---------------- ASGI app ----------------
# Streamable HTTP MCP lives under /mcp
app = mcp.streamable_http_app()

# ---------------- Run with python ----------------
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MCP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_PORT", "9000"))

    # Note: when running from inside the file, pass the ASGI app object directly.
    uvicorn.run(app, host=host, port=port)
