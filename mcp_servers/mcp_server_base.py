# mcp_server_base.py
import os
import uvicorn
from mcp.server.fastmcp import FastMCP

def serve(mcp: FastMCP, default_port: int):
    app = mcp.streamable_http_app()
    host = os.getenv("MCP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_PORT", str(default_port)))
    uvicorn.run(app, host=host, port=port)