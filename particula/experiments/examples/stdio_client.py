"""Review the same JSON through a short-lived local stdio child."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    """Pass only the reviewed handle and digest to the execution tool."""
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "particula.experiments.mcp"]
    )
    document = json.loads(
        Path(__file__).with_name("brownian.json").read_bytes()
    )
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        preview = await session.call_tool(
            "plan_experiment", {"document": document}
        )
        print(preview.content)
        if preview.isError or input("Run this local case? [y/N] ") != "y":
            return
        review = {
            k: preview.structuredContent[k] for k in ("handle", "plan_sha256")
        }
        result = await session.call_tool("run_experiment", review)
        print(result.content)


if __name__ == "__main__":
    asyncio.run(main())
