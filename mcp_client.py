"""Fetches information from the MCP server named in MCP_SERVER_URL.

With no URL set, or if the server can't be reached at startup, TOOLS is empty
and the app runs with its local tool only.
"""

import asyncio
import json
import logging
import os
import threading

from mcp import Client

logger = logging.getLogger(__name__)

URL = os.getenv("MCP_SERVER_URL", "").strip()
TIMEOUT = 30  # seconds

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, name="mcp-client", daemon=True).start()


def _wait(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(TIMEOUT)


async def _request(method: str, *args):
    # One short connection per request, so a restarted server needs no handling here.
    async with Client(URL) as client:
        return await getattr(client, method)(*args)


def _list_tools() -> set[str]:
    if not URL:
        return set()
    try:
        return {t.name for t in _wait(_request("list_tools")).tools}
    except Exception:
        logger.exception("Could not reach the MCP server at MCP_SERVER_URL")
        return set()


TOOLS = _list_tools()


def call_tool(name: str, arguments: dict):
    """Call a tool on the MCP server and return its result as plain Python data."""
    result = _wait(_request("call_tool", name, arguments))
    if result.is_error:
        raise RuntimeError(f"MCP tool {name} failed: {result.content[0].text}")
    data = result.structured_content
    if data is None:  # the server sent text only
        text = "".join(getattr(c, "text", "") for c in result.content)
        try:
            return json.loads(text)
        except ValueError:
            return text
    # MCP wraps results that are not objects (lists, strings) as {"result": ...}.
    return data["result"] if set(data) == {"result"} else data
