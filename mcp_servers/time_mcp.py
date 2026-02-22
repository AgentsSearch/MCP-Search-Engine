# mcp_time_tools.py
from datetime import datetime, timezone
from mcp.server.fastmcp import FastMCP
from mcp_server_base import serve

mcp = FastMCP("time_tools")

@mcp.tool()
def now_utc() -> str:
    """Current UTC time (ISO 8601)."""
    return datetime.now(timezone.utc).isoformat()

@mcp.tool()
def unix_timestamp() -> int:
    """Current Unix timestamp (UTC)."""
    return int(datetime.now(timezone.utc).timestamp())

if __name__ == "__main__":
    serve(mcp, default_port=9000)