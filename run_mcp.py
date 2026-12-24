"""Start the MCP server: python /path/to/rag-resume-screener/run_mcp.py

It sits at the repo root so MCP clients can launch it from any working directory.
"""
from app.mcp_server import main

if __name__ == "__main__":
    main()
