# mcp_math_tools.py
import math
from statistics import mean, median
from mcp.server.fastmcp import FastMCP
from mcp_server_base import serve

mcp = FastMCP("math_tools")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@mcp.tool()
def sqrt(x: float) -> float:
    """Square root."""
    return math.sqrt(x)

@mcp.tool()
def stats(values: list[float]) -> dict:
    """Return simple stats for a list: mean, median, min, max, count."""
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
    }

if __name__ == "__main__":
    serve(mcp, default_port=8000)