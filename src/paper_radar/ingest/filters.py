"""類別過濾與關鍵字標記。關鍵字只做標記，不丟棄論文。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from paper_radar.models import Paper


def in_target_categories(paper: Paper, categories: Iterable[str]) -> bool:
    targets = set(categories)
    return any(c in targets for c in paper.categories)


class KeywordTagger:
    """以字詞邊界、大小寫不敏感比對 title + abstract。

    片語中的空白與連字號視為可互換，例如 "multi-modal" 也會命中 "multi modal"。
    """

    def __init__(self, rules: Mapping[str, Iterable[str]]) -> None:
        self._patterns: dict[str, re.Pattern[str]] = {}
        for tag, phrases in rules.items():
            alternatives = [self._phrase_regex(p) for p in phrases if p.strip()]
            if alternatives:
                self._patterns[tag] = re.compile(
                    r"(?<![\w])(?:" + "|".join(alternatives) + r")(?![\w])", re.IGNORECASE
                )

    @staticmethod
    def _phrase_regex(phrase: str) -> str:
        tokens = re.split(r"[\s\-]+", phrase.strip())
        return r"[\s\-]+".join(re.escape(t) for t in tokens if t)

    @property
    def tags(self) -> list[str]:
        return list(self._patterns)

    def tag_text(self, text: str) -> set[str]:
        return {tag for tag, pat in self._patterns.items() if pat.search(text)}

    def tag(self, paper: Paper) -> set[str]:
        return self.tag_text(f"{paper.title}\n{paper.abstract}")
