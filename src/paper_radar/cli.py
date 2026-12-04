"""paper-radar CLI。"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from paper_radar import __version__
from paper_radar.config import ProjectConfig, Settings, load_project_config
from paper_radar.envcheck import run_checks
from paper_radar.ingest.filters import KeywordTagger
from paper_radar.ingest.harvest import Harvester, NotBackfilledError
from paper_radar.ingest.oai_client import HarvestError, OaiClient
from paper_radar.ingest.parser import OaiError
from paper_radar.storage.db import HarvestStats, PaperStore

app = typer.Typer(help="paper-radar：arXiv 論文追蹤問答助理", no_args_is_help=True)


def _fail(message: str) -> typer.Exit:
    """印出一行錯誤（stderr）並回傳 exit code 1，不顯示 traceback。"""
    typer.secho(f"錯誤：{message}", fg=typer.colors.RED, err=True)
    return typer.Exit(1)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _load() -> tuple[Settings, ProjectConfig]:
    settings = Settings()
    return settings, load_project_config(settings.config_path)


def _summary(stats: HarvestStats) -> str:
    return (
        f"新增 {stats.inserted}、更新 {stats.updated}、未變 {stats.unchanged}、"
        f"刪除 {stats.deleted}、舊版忽略 {stats.stale}、非目標類別 {stats.skipped}"
    )


@app.command()
def version() -> None:
    """顯示版本。"""
    typer.echo(__version__)


@app.command("check-env")
def check_env(
    network: Annotated[bool, typer.Option(help="同時檢查 arXiv OAI-PMH 連線")] = False,
) -> None:
    """檢查 Python、GPU、Qdrant、Ollama、SQLite。"""
    settings, project = _load()
    results = run_checks(settings, project.arxiv, network=network)
    for r in results:
        mark = "OK " if r.ok else ("FAIL" if r.required else "WARN")
        typer.echo(f"[{mark}] {r.name:<10} {r.detail}")
    if any(not r.ok and r.required for r in results):
        raise typer.Exit(1)


@app.command()
def backfill(
    since: Annotated[str | None, typer.Option(help="起始日 YYYY-MM-DD，預設用 config")] = None,
    until: Annotated[str | None, typer.Option(help="結束日 YYYY-MM-DD，預設今天（UTC）")] = None,
    set_spec: Annotated[
        list[str] | None, typer.Option("--set", help="只抓指定 set，可重複；預設全部")
    ] = None,
    verbose: bool = False,
) -> None:
    """回補：按月抓取 datestamp 區間內的論文，可中斷續跑。"""
    _setup_logging(verbose)
    settings, project = _load()
    start = date.fromisoformat(since) if since else project.arxiv.backfill_start
    end = date.fromisoformat(until) if until else None
    with (
        OaiClient(project.arxiv) as client,
        PaperStore(settings.resolved_db_path) as store,
    ):
        harvester = Harvester(client, store, project.arxiv, KeywordTagger(project.keywords))
        try:
            stats = harvester.backfill(start, end, sets=set_spec or None)
        except (HarvestError, OaiError) as exc:
            raise _fail(f"{exc}。已完成的月份已存檔，重跑會從失敗的月份續抓。") from None
        typer.echo(f"回補完成（{client.request_count} 次請求）：{_summary(stats)}")


@app.command("fetch-daily")
def fetch_daily(verbose: bool = False) -> None:
    """每日增量：從上次抓到的日期抓到今天。"""
    _setup_logging(verbose)
    settings, project = _load()
    with (
        OaiClient(project.arxiv) as client,
        PaperStore(settings.resolved_db_path) as store,
    ):
        harvester = Harvester(client, store, project.arxiv, KeywordTagger(project.keywords))
        try:
            stats = harvester.daily()
        except NotBackfilledError as exc:
            raise _fail(str(exc)) from None
        except (HarvestError, OaiError) as exc:
            raise _fail(f"{exc}。失敗的 set 已回滾，可以直接重跑。") from None
        typer.echo(f"增量完成（{client.request_count} 次請求）：{_summary(stats)}")


@app.command()
def retag() -> None:
    """依目前 config.yaml 的關鍵字重新標記全部論文（不重抓）。"""
    settings, project = _load()
    tagger = KeywordTagger(project.keywords)
    with PaperStore(settings.resolved_db_path) as store:
        tags = {
            pid: tagger.tag_text(f"{title}\n{abstract}")
            for pid, title, abstract in store.iter_title_abstracts()
        }
        store.replace_all_tags(tags)
        hit = sum(1 for t in tags.values() if t)
        typer.echo(f"重新標記 {len(tags)} 篇，其中 {hit} 篇至少命中一個關鍵字")


@app.command()
def stats(
    as_json: Annotated[bool, typer.Option("--json", help="輸出 JSON")] = False,
) -> None:
    """資料庫統計：總數、類別、關鍵字、每月投稿數。"""
    settings, _ = _load()
    db = settings.resolved_db_path
    if not Path(db).exists():
        typer.echo(f"資料庫不存在：{db}，請先執行 backfill")
        raise typer.Exit(1)
    with PaperStore(db) as store:
        s = store.stats()
    if as_json:
        typer.echo(json.dumps(s, ensure_ascii=False, indent=2))
        return
    typer.echo(f"論文 {s['papers']} 篇（已刪除 {s['deleted']}，待重新索引 {s['needs_reindex']}）")
    typer.echo(f"已完成抓取窗 {s['harvest_windows']} 個")
    for title, key in [
        ("primary category", "by_primary_category"),
        ("關鍵字標記", "by_tag"),
        ("每月投稿數（v1 日期）", "by_submit_month"),
    ]:
        typer.echo(f"\n== {title} ==")
        for k, v in s[key].items():  # type: ignore[attr-defined]
            typer.echo(f"  {k:<20} {v}")


if __name__ == "__main__":
    app()
