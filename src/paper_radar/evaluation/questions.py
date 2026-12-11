"""讀取評估題庫（eval/questions/questions.jsonl）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    pair: str
    lang: str
    question: str
    relevant_ids: tuple[str, ...]
    answerable: bool
    key_points: tuple[str, ...]
    status: str


def load_questions(path: Path, confirmed_only: bool = True) -> list[Question]:
    out: list[Question] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if confirmed_only and q["status"] != "confirmed":
            continue
        out.append(
            Question(
                id=q["id"],
                pair=q["pair"],
                lang=q["lang"],
                question=q["question"],
                relevant_ids=tuple(q["relevant_ids"]),
                answerable=bool(q["answerable"]),
                key_points=tuple(q.get("key_points", [])),
                status=q["status"],
            )
        )
    return out
