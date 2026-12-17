"""每日新論文摘要：當天入庫、帶關鍵字標記的論文，由本機 LLM 依摘要寫成繁體中文重點。"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from paper_radar.qa import ChatModel

DIGEST_PROMPT = """你是論文摘要助理。根據使用者提供的論文標題與摘要，用繁體中文寫 2 到 3 句重點：
解決什麼問題、用什麼方法、主要結果（摘要有數字就保留數字）。
規則：
1. 只根據提供的摘要，不要用自己的知識補充，也不要猜測。
2. 技術名詞、模型與資料集名稱保留英文。
3. 直接輸出重點，不要加標題、條列符號或「這篇論文」以外的開場白。"""

# OAI-PMH 的作者名約 1.2 萬個帶 LaTeX（例如 Bj\\"orn、Fran\\c{c}ois、S{\\o}lvi），顯示前轉成 Unicode
_LATEX_LETTERS = {
    "ss": "ß", "aa": "å", "AA": "Å", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ",
    "dh": "ð", "DH": "Ð", "dj": "đ", "DJ": "Đ", "th": "þ", "TH": "Þ",
    "o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "i": "ı", "j": "ȷ",
}  # fmt: skip
_LATEX_ACCENTS = {
    "'": "\u0301", '"': "\u0308", "`": "\u0300", "^": "\u0302", "~": "\u0303",
    "=": "\u0304", ".": "\u0307", "v": "\u030c", "u": "\u0306", "c": "\u0327",
    "k": "\u0328", "H": "\u030b", "r": "\u030a",
}  # fmt: skip
_LETTER_NAMES = "|".join(sorted(_LATEX_LETTERS, key=len, reverse=True))
_LETTER_RE = re.compile(rf"\\({_LETTER_NAMES})(?![A-Za-z])")
_SYMBOL_ACCENT_RE = re.compile(r"\\(['\"`^~=.])\s*\{?\s*([^\W\d_])\}?")
_WORD_ACCENT_RE = re.compile(r"\\([vuckHr])(?:\{\s*([^\W\d_])\s*\}|\s+([^\W\d_]))")


def clean_author(name: str) -> str:
    def letter(m: re.Match[str]) -> str:
        return _LATEX_LETTERS[m.group(1)]

    def accent(m: re.Match[str]) -> str:
        base = m.group(2) or m.group(3)
        return base + _LATEX_ACCENTS[m.group(1)]

    out = _LETTER_RE.sub(letter, name)
    # ı、ȷ 加重音時用原本的 i、j
    out = _SYMBOL_ACCENT_RE.sub(accent, out.replace("{ı}", "ı"))
    out = _WORD_ACCENT_RE.sub(accent, out)
    out = out.replace("ı\u0301", "í").replace("ı\u0308", "ï").replace("ı\u0300", "ì")
    out = out.replace("ı\u0302", "î").replace("\\_", "_").replace("\\&", "&")
    out = out.replace("{", "").replace("}", "")
    return unicodedata.normalize("NFC", out)


def short_authors(authors: Sequence[str], limit: int = 3) -> str:
    names = [clean_author(a) for a in authors]
    if len(names) <= limit:
        return ", ".join(names)
    return f"{', '.join(names[:limit])} et al."


@dataclass(frozen=True)
class DigestEntry:
    arxiv_id: str
    title: str
    authors: tuple[str, ...]
    tags: tuple[str, ...]
    primary_category: str
    first_submitted: str  # YYYY-MM-DD
    summary: str


def summarize_paper(title: str, abstract: str, llm: ChatModel) -> str:
    messages = [
        {"role": "system", "content": DIGEST_PROMPT},
        {"role": "user", "content": f"標題：{title.strip()}\n\n摘要：{abstract.strip()}"},
    ]
    # 模型偶爾輸出不完整的 UTF-8 位元組，Ollama 會換成 U+FFFD，直接去掉
    return " ".join(llm.chat(messages).replace("\ufffd", "").split())


def build_digest(
    rows: Sequence[Mapping[str, str]],
    llm: ChatModel,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[DigestEntry]:
    """rows：PaperStore.papers_added_on 的結果。"""
    entries = []
    for i, r in enumerate(rows, start=1):
        if progress:
            progress(i, len(rows), r["arxiv_id"])
        entries.append(
            DigestEntry(
                arxiv_id=r["arxiv_id"],
                title=" ".join(r["title"].split()),
                authors=tuple(json.loads(r["authors_json"] or "[]")),
                tags=tuple((r["tags"] or "").split()),
                primary_category=r["primary_category"] or "",
                first_submitted=(r["first_submitted"] or "")[:10],
                summary=summarize_paper(r["title"], r["abstract"], llm),
            )
        )
    return entries


def render_digest(
    day: date, entries: Sequence[DigestEntry], tag_order: Sequence[str], model: str
) -> str:
    """依 tag_order 分組；有多個標記的論文放在順序最前面的那組，其餘標記列在條目內。"""
    lines = [f"# 新論文摘要 {day.isoformat()}", ""]
    if not entries:
        lines.append("今天沒有符合關鍵字的新論文。")
        return "\n".join(lines) + "\n"
    lines += [
        f"共 {len(entries)} 篇（{day.isoformat()} 入庫、符合關鍵字標記）。"
        f"重點由本機 LLM（{model}）依 arXiv 摘要產生，可能有誤，請以原文為準。",
        "",
    ]
    rank = {t: i for i, t in enumerate(tag_order)}
    groups: dict[str, list[DigestEntry]] = {}
    for e in entries:
        first = min(e.tags, key=lambda t: (rank.get(t, len(rank)), t)) if e.tags else "other"
        groups.setdefault(first, []).append(e)
    for tag in sorted(groups, key=lambda t: (rank.get(t, len(rank)), t)):
        lines += [f"## {tag}（{len(groups[tag])}）", ""]
        for e in groups[tag]:
            meta = [short_authors(e.authors), e.primary_category, f"投稿 {e.first_submitted}"]
            others = [t for t in e.tags if t != tag]
            if others:
                meta.append("也標記 " + "、".join(others))
            lines += [
                f"### [{e.title}](https://arxiv.org/abs/{e.arxiv_id})",
                "",
                f"`arXiv:{e.arxiv_id}` · " + " · ".join(m for m in meta if m),
                "",
                e.summary,
                "",
            ]
    return "\n".join(lines)
