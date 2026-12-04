from __future__ import annotations

from datetime import UTC, datetime

import pytest

from paper_radar.ingest.parser import OaiError, parse_list_records, split_authors


def test_real_page_parses_records_and_token(fixture_bytes):
    page = parse_list_records(fixture_bytes("list_records_page1.xml"))

    assert [p.arxiv_id for p in page.papers] == ["2408.12633", "2505.15355"]
    assert page.deleted == []
    assert page.resumption_token is not None
    assert page.resumption_token.startswith("verb%3DListRecords")

    p = page.papers[0]
    assert p.title.startswith("Evolutionary modelling reveals")
    assert p.categories == ("cs.SD", "eess.AS", "physics.soc-ph")
    assert p.primary_category == "cs.SD"
    assert p.latest_version == 6
    assert p.first_submitted == datetime(2024, 8, 22, 13, 51, 11, tzinfo=UTC)
    assert p.oai_datestamp == "2026-11-02"
    assert p.authors[0] == "John M McBride"
    assert len(p.authors) == 5
    assert "Harmony's importance" in p.abstract  # HTML entity 已解碼
    assert "cs:cs:SD" in p.set_specs


def test_empty_resumption_token_means_last_page(fixture_bytes):
    page = parse_list_records(fixture_bytes("list_records_page2.xml"))
    assert [p.arxiv_id for p in page.papers] == ["2508.07375"]
    assert page.resumption_token is None


def test_deleted_record_old_style_id_and_whitespace(fixture_bytes):
    page = parse_list_records(fixture_bytes("deleted_and_edge.xml"))

    assert [d.arxiv_id for d in page.deleted] == ["2401.99999"]
    assert page.resumption_token is None
    assert page.complete_list_size == 2

    p = page.papers[0]
    assert p.arxiv_id == "cs/0112017"
    assert p.title == "A Multi-Line Title About Speech Emotion Recognition"
    assert p.abstract == "We study emotional speech with a fragment-based model."
    # 版本順序亂序也要正確
    assert p.latest_version == 2
    assert p.first_submitted.year == 2001
    assert p.authors == ("A. Smith (MIT, USA)", "B. Lee", "C. Wu")
    assert p.journal_ref == "Proc. Test Conf. 2002"
    assert p.doi == "10.1000/test.0001"


def test_no_records_match_is_empty_page(fixture_bytes):
    page = parse_list_records(fixture_bytes("error_no_records.xml"))
    assert page.papers == [] and page.deleted == [] and page.resumption_token is None


def test_other_oai_error_raises(fixture_bytes):
    with pytest.raises(OaiError) as exc:
        parse_list_records(fixture_bytes("error_bad_argument.xml"))
    assert exc.value.code == "badArgument"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A. B, C. D and E. F", ("A. B", "C. D", "E. F")),
        ("Alexander Andersson and Sandra Ng", ("Alexander Andersson", "Sandra Ng")),
        ("X (Univ. A, B), Y", ("X (Univ. A, B)", "Y")),
        ("Solo Author", ("Solo Author",)),
        ("A, B, and C", ("A", "B", "C")),
        ("", ()),
    ],
)
def test_split_authors(raw, expected):
    assert split_authors(raw) == expected
