"""paper-radar CLI。"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from qdrant_client import QdrantClient

from paper_radar import __version__
from paper_radar.config import ProjectConfig, Settings, load_project_config
from paper_radar.digest import build_digest, render_digest
from paper_radar.envcheck import run_checks
from paper_radar.evaluation.qa_eval import QARecord, format_qa_report, run_qa_eval
from paper_radar.evaluation.questions import Question, load_questions
from paper_radar.evaluation.retrieval_eval import format_report, run_retrieval_eval
from paper_radar.index.embedder import Embedder
from paper_radar.index.indexer import IndexStats, index_pending
from paper_radar.index.reranker import Reranker
from paper_radar.index.store import PaperIndex
from paper_radar.ingest.filters import KeywordTagger
from paper_radar.ingest.harvest import Harvester, NotBackfilledError
from paper_radar.ingest.oai_client import HarvestError, OaiClient
from paper_radar.ingest.parser import OaiError, normalize_arxiv_id
from paper_radar.models import DeletedRecord
from paper_radar.qa import PROMPTS, OllamaClient, QAResult, answer_question, translate_query
from paper_radar.retrieval import RetrievalSpec, Retriever, all_spec_names
from paper_radar.storage.db import HarvestStats, PaperStore, UpsertOutcome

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


def _make_client(project: ProjectConfig) -> OaiClient:
    """建立 OAI client；測試時以 monkeypatch 換成 MockTransport 版本。"""
    return OaiClient(project.arxiv)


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
        _make_client(project) as client,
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
        _make_client(project) as client,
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
def add(
    ids: Annotated[list[str], typer.Argument(help="arXiv id 或網址，可多個")],
    note: Annotated[str, typer.Option(help="備註，例如「題庫 q002」")] = "",
) -> None:
    """手動加入指定論文（不受分類與回補範圍限制），已存在則更新為最新版本。"""
    settings, project = _load()
    tagger = KeywordTagger(project.keywords)
    failed: list[str] = []
    with (
        _make_client(project) as client,
        PaperStore(settings.resolved_db_path) as store,
    ):
        for raw in ids:
            try:
                pid = normalize_arxiv_id(raw)
                record = client.get_record(pid)
            except (ValueError, OaiError, HarvestError) as exc:
                typer.secho(f"[FAIL] {raw}: {exc}", fg=typer.colors.RED, err=True)
                failed.append(raw)
                continue
            if isinstance(record, DeletedRecord):
                typer.secho(f"[FAIL] {pid}: arXiv 上已刪除", fg=typer.colors.RED, err=True)
                failed.append(raw)
                continue
            with store.transaction():
                outcome = store.upsert_paper(record, tagger.tag(record))
                store.mark_manual(pid, note)
            label = {
                UpsertOutcome.INSERTED: "新增",
                UpsertOutcome.UPDATED: "更新",
                UpsertOutcome.UNCHANGED: "已存在",
                UpsertOutcome.STALE: "已存在（資料庫版本較新）",
            }.get(outcome, outcome.value)
            typer.echo(
                f"[{label}] {pid} v{record.latest_version} [{' '.join(record.categories)}] "
                f"{record.first_submitted:%Y-%m-%d} | {record.title}"
            )
    if failed:
        raise _fail(f"{len(failed)} 篇失敗：{', '.join(failed)}")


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
    typer.echo(f"已完成抓取窗 {s['harvest_windows']} 個，手動加入 {s['manual']} 篇")
    for title, key in [
        ("primary category", "by_primary_category"),
        ("關鍵字標記", "by_tag"),
        ("每月投稿數（v1 日期）", "by_submit_month"),
    ]:
        typer.echo(f"\n== {title} ==")
        for k, v in s[key].items():  # type: ignore[attr-defined]
            typer.echo(f"  {k:<20} {v}")


# ---- 向量索引與檢索 ----
def _make_embedder(project: ProjectConfig) -> Embedder:
    """建立 embedder；測試時以 monkeypatch 換成假的。"""
    from paper_radar.index.embedder import BgeM3Embedder

    return BgeM3Embedder(project.embedding)


def _make_qdrant(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def _open_index(settings: Settings, project: ProjectConfig, dim: int) -> PaperIndex:
    try:
        client = _make_qdrant(settings)
        index = PaperIndex(client, project.index.collection, dim)
        index.exists()
    except Exception as exc:  # 連線錯誤型別依 transport 而異
        raise _fail(
            f"連不上 Qdrant（{settings.qdrant_url}）：{exc}。先執行 docker compose up -d"
        ) from None
    return index


@app.command()
def index(
    rebuild: Annotated[bool, typer.Option(help="刪除 collection 並全部重建")] = False,
    limit: Annotated[int | None, typer.Option(help="最多處理幾篇（測試用）")] = None,
    verbose: bool = False,
) -> None:
    """把待索引的論文（新增或更新過的）向量化並寫入 Qdrant。"""
    _setup_logging(verbose)
    settings, project = _load()
    embedder = _make_embedder(project)
    idx = _open_index(settings, project, embedder.dim)
    with PaperStore(settings.resolved_db_path) as store:
        if rebuild:
            idx.ensure_collection(recreate=True)
            store.mark_all_for_reindex()
        else:
            idx.ensure_collection()
        total = store.stats()["needs_reindex"]
        typer.echo(f"待索引 {total} 篇（模型 {embedder.name}，collection {idx.collection}）")

        def progress(s: IndexStats) -> None:
            done = s.indexed + s.removed
            rate = done / s.seconds if s.seconds else 0.0
            typer.echo(f"  {done}/{total}  {rate:.0f} 篇/秒")

        stats = index_pending(
            store, idx, embedder, chunk=project.index.upsert_chunk, limit=limit, progress=progress
        )
    typer.echo(
        f"完成：寫入 {stats.indexed}、移除 {stats.removed}，{stats.seconds:.0f} 秒；"
        f"collection 共 {idx.count()} 篇"
    )


def _make_reranker(project: ProjectConfig) -> Reranker:
    """建立 reranker；測試時以 monkeypatch 換成假的。"""
    from paper_radar.index.reranker import BgeReranker

    return BgeReranker(project.rerank)


def _make_retriever(store: PaperStore, rerank: bool = False) -> Retriever:
    settings, project = _load()
    embedder = _make_embedder(project)
    idx = _open_index(settings, project, embedder.dim)
    if not idx.exists():
        raise _fail("向量索引不存在，請先執行 paper-radar index")
    return Retriever(
        embedder,
        idx,
        store,
        prefetch_k=project.retrieval.prefetch_k,
        reranker=_make_reranker(project) if rerank else None,
        rerank_candidates=project.rerank.candidates,
    )


def _parse_spec(text: str) -> RetrievalSpec:
    try:
        return RetrievalSpec.parse(text)
    except ValueError as exc:
        raise _fail(str(exc)) from None


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="查詢（中英文皆可）")],
    mode: Annotated[
        str, typer.Option(help="dense | sparse | hybrid，可加 +rerank（例如 hybrid+rerank）")
    ] = "hybrid+rerank",
    k: Annotated[int, typer.Option("-k", help="回傳篇數")] = 10,
) -> None:
    """檢索相關論文（不經過 LLM）。"""
    settings, _ = _load()
    spec = _parse_spec(mode)
    with PaperStore(settings.resolved_db_path) as store:
        results = _make_retriever(store, rerank=spec.rerank).search(
            query, spec.mode, k, rerank=spec.rerank
        )
    for r in results:
        typer.echo(f"{r.rank:>2}. [{r.arxiv_id}] {r.first_submitted}  {r.score:.4f}  {r.title}")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="問題（中英文皆可）")],
    k: Annotated[int | None, typer.Option("-k", help="送進 LLM 的論文篇數")] = None,
) -> None:
    """問答：檢索（預設 hybrid+rerank）→ 本機 LLM 根據摘要回答，附 arXiv 出處；證據不足時拒答。"""
    settings, project = _load()
    spec = _parse_spec(project.qa.retrieval)
    with PaperStore(settings.resolved_db_path) as store:
        retriever = _make_retriever(store, rerank=spec.rerank)
        llm = OllamaClient(settings.ollama_url, project.qa)
        try:
            r = answer_question(
                question,
                retriever,
                llm,
                k or project.qa.context_k,
                spec,
                prompt_version=project.qa.prompt_version,
                translate=project.qa.translate_query,
                include_authors=project.qa.context_authors,
            )
        except httpx.HTTPError as exc:
            raise _fail(
                f"呼叫 Ollama 失敗（{settings.ollama_url}，模型 {project.qa.model}）：{exc}"
            ) from None
        finally:
            llm.close()
    typer.echo(r.answer)
    typer.echo("\n---")
    if r.refused:
        typer.echo("狀態：拒答（參考論文不足以回答）")
    elif r.uncited:
        typer.secho("警告：回答沒有附任何出處", fg=typer.colors.YELLOW)
    if r.invalid_citations:
        typer.secho(
            f"警告：引用了檢索結果以外的編號：{', '.join(r.invalid_citations)}",
            fg=typer.colors.YELLOW,
        )
    typer.echo(f"參考論文（{spec} 前 {len(r.contexts)} 篇，{r.seconds:.1f} 秒）：")
    for c in r.contexts:
        mark = "*" if c.arxiv_id in r.citations else " "
        typer.echo(f" {mark} [{c.arxiv_id}] {c.first_submitted}  {c.title}")
    typer.echo("（* 表示回答中有引用）")


@app.command("eval-retrieval")
def eval_retrieval(
    questions: Annotated[Path, typer.Option(help="題庫")] = Path("eval/questions/questions.jsonl"),
    mode: Annotated[
        list[str] | None,
        typer.Option(help="要比較的檢索方式，可重複（例如 dense、hybrid+rerank）；預設全部"),
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="結果輸出目錄")] = Path("eval/results"),
    cutoff: Annotated[
        str | None,
        typer.Option(help="語料快照日 YYYY-MM-DD（含），預設用 config；'none' 表示用整個索引"),
    ] = None,
    translate: Annotated[
        bool, typer.Option(help="中文題先用 LLM 翻成英文再檢索（需要 Ollama）")
    ] = False,
) -> None:
    """檢索評估：Recall@k、MRR、nDCG（bootstrap 95% CI），模式間與中英間 Wilcoxon 檢定。"""
    settings, project = _load()
    qs = load_questions(questions)
    specs = [_parse_spec(m) for m in (mode or all_spec_names())]
    modes = [str(s) for s in specs]
    snapshot = _resolve_snapshot(cutoff, project)
    with PaperStore(settings.resolved_db_path) as store:
        retriever = _make_retriever(store, rerank=any(s.rerank for s in specs))
        excluded = _snapshot_exclusions(store, snapshot, qs)

        llm = OllamaClient(settings.ollama_url, project.qa) if translate else None
        translated: dict[str, str] = {}  # 每題只翻一次，各檢索方式共用

        def run(query: str, m: str, depth: int) -> list[str]:
            if llm is not None:
                if query not in translated:
                    translated[query] = translate_query(query, llm)
                query = translated[query]
            s = RetrievalSpec.parse(m)
            hits = retriever.search_ids(query, s.mode, depth, exclude=excluded, rerank=s.rerank)
            return [pid for pid, _ in hits]

        try:
            result = run_retrieval_eval(qs, run, modes, seed=project.qa.seed)
        finally:
            if llm is not None:
                llm.close()
        result["meta"] = _eval_meta(project, store, retriever, snapshot, excluded, questions)
        result["meta"]["translate_query"] = translate
        result["meta"]["translations"] = {q: t for q, t in translated.items() if q != t}
    _echo_corpus(result["meta"])
    out = _write_result(out_dir, "retrieval", result)
    typer.echo(format_report(result))
    typer.echo(f"\n完整結果：{out}")


@app.command("eval-qa")
def eval_qa(
    questions: Annotated[Path, typer.Option(help="題庫")] = Path("eval/questions/questions.jsonl"),
    out_dir: Annotated[Path, typer.Option(help="結果輸出目錄")] = Path("eval/results"),
    cutoff: Annotated[
        str | None,
        typer.Option(help="語料快照日 YYYY-MM-DD（含），預設用 config；'none' 表示用整個索引"),
    ] = None,
    k: Annotated[int | None, typer.Option("-k", help="送進 LLM 的論文篇數")] = None,
    prompt_version: Annotated[
        str | None, typer.Option(help="prompt 版本（v1、v2），預設用 config")
    ] = None,
    translate: Annotated[
        bool | None,
        typer.Option("--translate/--no-translate", help="中文題先翻成英文再檢索，預設用 config"),
    ] = None,
    authors: Annotated[
        bool | None,
        typer.Option("--authors/--no-authors", help="參考論文附上作者，預設用 config"),
    ] = None,
) -> None:
    """問答評估：拒答正確率、引用正確率（含不可回答題），中英提問 McNemar 檢定。"""
    settings, project = _load()
    overrides: dict[str, Any] = {}
    if prompt_version is not None:
        if prompt_version not in PROMPTS:
            raise _fail(f"未知的 prompt 版本：{prompt_version}（可用：{', '.join(PROMPTS)}）")
        overrides["prompt_version"] = prompt_version
    if translate is not None:
        overrides["translate_query"] = translate
    if authors is not None:
        overrides["context_authors"] = authors
    project = project.model_copy(update={"qa": project.qa.model_copy(update=overrides)})
    qs = load_questions(questions)
    spec = _parse_spec(project.qa.retrieval)
    context_k = k or project.qa.context_k
    snapshot = _resolve_snapshot(cutoff, project)
    with PaperStore(settings.resolved_db_path) as store:
        retriever = _make_retriever(store, rerank=spec.rerank)
        excluded = _snapshot_exclusions(store, snapshot, qs)
        llm = OllamaClient(settings.ollama_url, project.qa)

        def answer(question: str) -> QAResult:
            return answer_question(
                question,
                retriever,
                llm,
                context_k,
                spec,
                exclude=excluded,
                prompt_version=project.qa.prompt_version,
                translate=project.qa.translate_query,
                include_authors=project.qa.context_authors,
            )

        def progress(i: int, n: int, rec: QARecord) -> None:
            status = "拒答" if rec.refused else f"引用 {len(rec.citations)} 篇"
            typer.echo(f"[{i}/{n}] {rec.qid}  {status}  {rec.seconds:.1f}s", err=True)

        try:
            result = run_qa_eval(qs, answer, seed=project.qa.seed, progress=progress)
        except httpx.HTTPError as exc:
            raise _fail(
                f"呼叫 Ollama 失敗（{settings.ollama_url}，模型 {project.qa.model}）：{exc}"
            ) from None
        finally:
            llm.close()
        result["meta"] = _eval_meta(project, store, retriever, snapshot, excluded, questions)
        result["meta"].update(
            {"qa": project.qa.model_dump(), "retrieval": str(spec), "context_k": context_k}
        )
    _echo_corpus(result["meta"])
    out = _write_result(out_dir, "qa", result)
    typer.echo(format_qa_report(result))
    typer.echo(f"\n完整結果（含每題回答）：{out}")


@app.command()
def digest(
    day: Annotated[
        str | None, typer.Option("--date", help="入庫日 YYYY-MM-DD（UTC），預設今天")
    ] = None,
    out_dir: Annotated[Path | None, typer.Option(help="輸出目錄，預設 <data_dir>/digests")] = None,
) -> None:
    """新論文摘要：當天入庫、帶關鍵字標記的論文，由本機 LLM 依摘要寫重點，輸出 Markdown。"""
    settings, project = _load()
    try:
        target = date.fromisoformat(day) if day else datetime.now(UTC).date()
    except ValueError:
        raise _fail(f"日期格式應為 YYYY-MM-DD：{day}") from None
    tags = project.digest.tags or sorted(project.keywords)
    with PaperStore(settings.resolved_db_path) as store:
        rows = store.papers_added_on(target, tags)
    skipped = max(0, len(rows) - project.digest.max_papers)
    rows = rows[: project.digest.max_papers]
    note = f"（超過上限，略過 {skipped} 篇）" if skipped else ""
    typer.echo(f"{target}：{len(rows)} 篇{note}")
    llm = OllamaClient(settings.ollama_url, project.qa)

    def progress(i: int, n: int, arxiv_id: str) -> None:
        typer.echo(f"  [{i}/{n}] {arxiv_id}", err=True)

    try:
        entries = build_digest(rows, llm, progress=progress)
    except httpx.HTTPError as exc:
        raise _fail(
            f"呼叫 Ollama 失敗（{settings.ollama_url}，模型 {project.qa.model}）：{exc}"
        ) from None
    finally:
        llm.close()
    order = project.digest.tags or list(project.keywords)
    text = render_digest(target, entries, order, project.qa.model)
    if skipped:
        text += f"\n另有 {skipped} 篇超過每日上限（digest.max_papers），沒有摘要。\n"
    folder = out_dir or settings.data_dir / "digests"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{target.isoformat()}.md"
    out.write_text(text, encoding="utf-8")
    typer.echo(f"已寫入 {out}")


@app.command("mcp")
def mcp_serve() -> None:
    """啟動 MCP server（stdio），讓 Claude Desktop 等 MCP client 檢索與問答（需要 --extra mcp）。"""
    try:
        from paper_radar.agent_tools import PaperRadarTools, ToolError, ToolSettings
        from paper_radar.mcp_server import build_server
    except ImportError:
        raise _fail("缺少 MCP 套件，請先執行：uv sync --extra embed --extra mcp") from None
    # stdout 是 MCP 協定通道：記錄一律寫 stderr，載入模型時第三方套件的 print 也轉到 stderr
    _setup_logging(verbose=False)
    settings, project = _load()

    def make_retriever() -> Retriever:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return _make_retriever(store, rerank=True)
        except typer.Exit:
            raise ToolError(
                f"向量索引無法使用（Qdrant：{settings.qdrant_url}），請確認 docker compose 已啟動"
            ) from None

    def make_llm() -> OllamaClient:
        return OllamaClient(settings.ollama_url, project.qa)

    tool_settings = ToolSettings(
        default_retrieval=project.qa.retrieval,
        context_k=project.qa.context_k,
        prompt_version=project.qa.prompt_version,
        translate=project.qa.translate_query,
        include_authors=project.qa.context_authors,
        keywords=project.keywords,
        digest_dir=settings.data_dir / "digests",
    )
    with PaperStore(settings.resolved_db_path, check_same_thread=False) as store:
        tools = PaperRadarTools(store, tool_settings, make_retriever, make_llm)
        build_server(tools).run("stdio")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="綁定位址；預設只開放本機")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="埠號")] = 7860,
) -> None:
    """啟動網頁介面（需要 uv sync --extra embed --extra web）。"""
    # Gradio 預設會把使用統計送到外部伺服器；本專案全部在本機執行，關閉
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    try:
        from paper_radar.web.app import CSS, build_app
        from paper_radar.web.backend import Backend
    except ImportError:
        raise _fail("缺少網頁介面套件，請先執行：uv sync --extra embed --extra web") from None
    settings, project = _load()
    spec = _parse_spec(project.qa.retrieval)
    with PaperStore(settings.resolved_db_path, check_same_thread=False) as store:
        retriever = _make_retriever(store, rerank=True)
        llm = OllamaClient(settings.ollama_url, project.qa)
        latest = store.recent_papers(1)
        header = (
            f"語料 {retriever.index.count():,} 篇"
            + (f"（最新投稿 {latest[0]['first_submitted'][:10]}）" if latest else "")
            + f" · 檢索 {spec} · LLM {project.qa.model} · 全部在本機執行"
        )
        backend = Backend(
            retriever,
            llm,
            store,
            project.qa.context_k,
            prompt_version=project.qa.prompt_version,
            translate=project.qa.translate_query,
            include_authors=project.qa.context_authors,
        )
        demo = build_app(
            backend, header=header, default_spec=str(spec), tags=sorted(project.keywords)
        )
        try:
            demo.launch(server_name=host, server_port=port, css=CSS)
        finally:
            llm.close()


def _resolve_snapshot(cutoff: str | None, project: ProjectConfig) -> date | None:
    if cutoff is None:
        return project.evaluation.corpus_cutoff
    return None if cutoff.lower() == "none" else date.fromisoformat(cutoff)


def _snapshot_exclusions(store: PaperStore, snapshot: date | None, qs: list[Question]) -> set[str]:
    """快照日之後入庫的論文；題庫標註的論文若不在快照語料中就中止，避免評估數字失真。"""
    excluded = store.ids_added_after(snapshot) if snapshot else set()
    known = set(store.get_papers({p for q in qs for p in q.relevant_ids}))
    bad = sorted({p for q in qs for p in q.relevant_ids if p not in known or p in excluded})
    if bad:
        raise _fail(f"題庫標註的論文不在評估語料中（未入庫或晚於快照日）：{', '.join(bad)}")
    return excluded


def _eval_meta(
    project: ProjectConfig,
    store: PaperStore,
    retriever: Retriever,
    snapshot: date | None,
    excluded: set[str],
    questions: Path,
) -> dict[str, Any]:
    indexed = retriever.index.count()
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "embedding": project.embedding.model_dump(),
        "collection": project.index.collection,
        "indexed_papers": indexed,
        "corpus_cutoff": snapshot.isoformat() if snapshot else None,
        "corpus_papers": store.count_added_through(snapshot) if snapshot else indexed,
        "excluded_after_cutoff": len(excluded),
        "prefetch_k": project.retrieval.prefetch_k,
        "rerank": project.rerank.model_dump(),
        "questions_file": str(questions),
        "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
    }


def _echo_corpus(meta: dict[str, Any]) -> None:
    typer.echo(
        f"語料：{meta['corpus_papers']} 篇（快照日 {meta['corpus_cutoff'] or '無'}，"
        f"排除之後入庫 {meta['excluded_after_cutoff']} 篇）"
    )


def _write_result(out_dir: Path, kind: str, result: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10
        )
    except OSError:
        return None
    return out.stdout.strip() or None


if __name__ == "__main__":
    app()
