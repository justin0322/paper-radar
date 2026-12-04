from __future__ import annotations

from typer.testing import CliRunner

from paper_radar.cli import app


def test_fetch_daily_without_backfill_prints_one_line_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "arxiv:\n  oai_base_url: https://oai.invalid/oai\n  sets: [cs:cs:SD]\n", encoding="utf-8"
    )
    monkeypatch.setenv("PAPER_RADAR_DB_PATH", str(tmp_path / "t.sqlite"))

    result = CliRunner().invoke(app, ["fetch-daily"])

    assert result.exit_code == 1
    assert "cs:cs:SD 還沒有任何抓取紀錄，請先執行 backfill" in result.output
    assert "Traceback" not in result.output


def test_stats_without_db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PAPER_RADAR_DB_PATH", str(tmp_path / "missing.sqlite"))
    result = CliRunner().invoke(app, ["stats"])
    assert result.exit_code == 1
    assert "資料庫不存在" in result.output
