"""Same-interpreter MCP transport and bounded Ollama client."""
import os
import sys
import asyncio
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect():
    params = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), 30)
            tools = (await asyncio.wait_for(session.list_tools(), 30)).tools
            yield session, tools
