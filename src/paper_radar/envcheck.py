"""環境檢查：Python、GPU、Docker 服務（Qdrant、Ollama）、SQLite、arXiv 連線。

PyTorch 要到檢索階段才是依賴；在那之前用 scripts/setup/check_env.sh 驗證 torch + CUDA。
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from paper_radar.config import ArxivConfig, Settings


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    required: bool = True


def _check_python() -> CheckResult:
    v = sys.version_info
    return CheckResult("python", v >= (3, 11), f"{v.major}.{v.minor}.{v.micro}")


def _check_gpu() -> CheckResult:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return CheckResult("gpu", False, "找不到 nvidia-smi")
    out = subprocess.run(
        [exe, "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if out.returncode != 0:
        return CheckResult("gpu", False, out.stderr.strip()[:200])
    return CheckResult("gpu", True, out.stdout.strip())


def _check_http(name: str, url: str, required: bool = True) -> CheckResult:
    try:
        r = httpx.get(url, timeout=5)
    except httpx.HTTPError as exc:
        return CheckResult(name, False, f"{url} 連不上（{type(exc).__name__}）", required)
    return CheckResult(name, r.status_code == 200, f"{url} → HTTP {r.status_code} {r.text[:80]}")


def _check_sqlite(path: Path) -> CheckResult:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        sqlite3.connect(str(path)).close()
    except (OSError, sqlite3.Error) as exc:
        return CheckResult("sqlite", False, f"{path}: {exc}")
    return CheckResult("sqlite", True, f"{path}（SQLite {sqlite3.sqlite_version}）")


def run_checks(settings: Settings, arxiv: ArxivConfig, network: bool) -> list[CheckResult]:
    checks: list[Callable[[], CheckResult]] = [
        _check_python,
        _check_gpu,
        lambda: _check_http("qdrant", f"{settings.qdrant_url}/healthz"),
        lambda: _check_http("ollama", f"{settings.ollama_url}/api/version"),
        lambda: _check_sqlite(settings.resolved_db_path),
    ]
    if network:
        checks.append(
            lambda: _check_http("arxiv-oai", f"{arxiv.oai_base_url}?verb=Identify", required=False)
        )
    return [c() for c in checks]
