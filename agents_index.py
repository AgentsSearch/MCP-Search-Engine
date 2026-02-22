# agents_index.py

SERVERS = [
    {
        "id": "math_tools",
        "name": "Math Tools",
        "description": "Math operations and statistics on numeric lists",
        "link": "http://127.0.0.1:8000/mcp",
        "tags": ["math"],
    },
    {
        "id": "time_tools",
        "name": "Time Tools",
        "description": "Time utilities like current UTC time and unix timestamps",
        "link": "http://127.0.0.1:9000/mcp",
        "tags": ["time"],
    },
    {
        "id": "text_tools",
        "name": "Text Tools",
        "description": "Text cleanup, word counting, and keyword extraction",
        "link": "http://127.0.0.1:9100/mcp",
        "tags": ["text"],
    },
    {
        "id": "web_tools",
        "name": "Web Tools",
        "description": "Fetch text from a URL for answering questions about web pages",
        "link": "http://127.0.0.1:9200/mcp",
        "tags": ["web"],
    },
]