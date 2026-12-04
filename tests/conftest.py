from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from paper_radar.config import ArxivConfig
from paper_radar.models import Paper, PaperVersion

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_bytes() -> Callable[[str], bytes]:
    return lambda name: (FIXTURES / name).read_bytes()


@pytest.fixture
def arxiv_cfg() -> ArxivConfig:
    return ArxivConfig(oai_base_url="https://oai.test/oai", max_retries=3)


class FakeClock:
    """假時鐘：sleep 只推進時間，記錄每次睡多久。"""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


def make_paper(
    arxiv_id: str = "2501.00001",
    versions: int = 1,
    title: str = "Speech Emotion Recognition with Self-Supervised Models",
    abstract: str = "We study speech emotion recognition.",
    categories: tuple[str, ...] = ("cs.CL", "eess.AS"),
    datestamp: str = "2026-11-01",
) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=("A. Author", "B. Author"),
        authors_raw="A. Author, B. Author",
        categories=categories,
        versions=tuple(
            PaperVersion(version=i, submitted=datetime(2025, 1, i, tzinfo=UTC))
            for i in range(1, versions + 1)
        ),
        oai_datestamp=datestamp,
    )
