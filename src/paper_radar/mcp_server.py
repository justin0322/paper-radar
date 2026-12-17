"""MCP server：把 PaperRadarTools 註冊成工具，讓 Claude Desktop 等 MCP client 直接查本機論文庫。

stdio 傳輸時 stdout 是協定通道，所有記錄都必須寫到 stderr。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from paper_radar.agent_tools import PaperRadarTools, ToolError

T = TypeVar("T")

INSTRUCTIONS = """paper-radar：本機 arXiv 論文庫（eess.AS、cs.SD、cs.CL；只有 metadata 與摘要）。
- 找論文用 search_papers；摘要多為英文，用英文關鍵詞查詢效果最好。
- 需要附出處的整合回答用 ask_papers（本機 LLM 只根據檢索到的摘要回答，證據不足會拒答）。
- 引用時請附 arXiv 編號與連結；不要宣稱論文裡有摘要沒寫到的內容。"""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _run(fn: Callable[[], T]) -> T:
    """預期中的錯誤（參數錯、找不到資料、服務沒開）轉成 MCP ToolError，訊息才會傳給模型。"""
    try:
        return fn()
    except ToolError as exc:
        raise MCPToolError(str(exc)) from None


def build_server(tools: PaperRadarTools) -> MCPServer:
    server = MCPServer(name="paper-radar", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY)
    def search_papers(
        query: str, k: int = 10, retrieval: str | None = None
    ) -> list[dict[str, Any]]:
        """檢索論文（不經 LLM），回傳標題、日期、分數、摘要與連結。

        Args:
            query: 查詢文字；用英文效果最好。
            k: 回傳篇數（1–30）。
            retrieval: dense | sparse | hybrid，可加 +rerank；預設 hybrid+rerank。
        """
        return _run(lambda: tools.search_papers(query, k, retrieval))

    @server.tool(annotations=READ_ONLY)
    def ask_papers(question: str) -> dict[str, Any]:
        """用本機 LLM 根據檢索到的論文摘要回答問題，每個說法附 arXiv 編號；證據不足時拒答。

        回傳 answer、refused、citations、references，以及 invalid_citations
        （引用了參考論文以外的編號）。
        中文或英文問題皆可，一題約數秒。

        Args:
            question: 問題。
        """
        return _run(lambda: tools.ask_papers(question))

    @server.tool(annotations=READ_ONLY)
    def get_paper(arxiv_id: str) -> dict[str, Any]:
        """依 arXiv 編號取得單篇論文的 metadata 與摘要（作者、分類、DOI、關鍵字標記等）。

        Args:
            arxiv_id: 例如 2205.10643、2205.10643v2 或 arXiv 網址。
        """
        return _run(lambda: tools.get_paper(arxiv_id))

    @server.tool(annotations=READ_ONLY)
    def recent_papers(tag: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """依投稿日由新到舊列出論文，可依關鍵字標記篩選。

        Args:
            tag: 關鍵字標記（ser、speech_llm 等，完整清單用 list_tags）；不填表示不限。
            limit: 篇數（1–30）。
        """
        return _run(lambda: tools.recent_papers(tag, limit))

    @server.tool(annotations=READ_ONLY)
    def list_tags() -> dict[str, list[str]]:
        """列出關鍵字標記與各自的關鍵字（論文標題或摘要含這些詞就會被標記）。"""
        return _run(lambda: tools.list_tags())

    @server.tool(annotations=READ_ONLY)
    def get_digest(date: str | None = None) -> dict[str, Any]:
        """取得每日新論文摘要（Markdown，本機 LLM 依摘要寫的繁體中文重點）。

        Args:
            date: 入庫日 YYYY-MM-DD；不填表示最新一份。
        """
        return _run(lambda: tools.get_digest(date))

    return server
