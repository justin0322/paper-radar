from __future__ import annotations

import json

import anyio
import pytest

pytest.importorskip("mcp")

from mcp.client.client import Client

from paper_radar.agent_tools import PaperRadarTools
from paper_radar.mcp_server import build_server

pytest_plugins = ["test_agent_tools"]


def test_server_lists_and_calls_tools(tools: PaperRadarTools) -> None:
    server = build_server(tools)

    async def run() -> None:
        async with Client(server) as client:
            listed = await client.list_tools()
            names = {t.name for t in listed.tools}
            assert names == {
                "search_papers",
                "ask_papers",
                "get_paper",
                "recent_papers",
                "list_tags",
                "get_digest",
            }
            assert all(t.annotations and t.annotations.read_only_hint for t in listed.tools)

            ok = await client.call_tool("get_paper", {"arxiv_id": "2501.00001"})
            assert not ok.is_error
            assert json.loads(ok.content[0].text)["tags"] == ["ser"]

            bad = await client.call_tool("get_paper", {"arxiv_id": "2999.99999"})
            assert bad.is_error
            assert "沒有 2999.99999" in bad.content[0].text

    anyio.run(run)
