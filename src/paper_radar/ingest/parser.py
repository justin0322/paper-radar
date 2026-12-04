"""解析 arXiv OAI-PMH `ListRecords`（metadataPrefix=arXivRaw）的 XML。"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

from paper_radar.models import DeletedRecord, OaiPage, Paper, PaperVersion

OAI_NS = "http://www.openarchives.org/OAI/2.0/"
RAW_NS = "http://arxiv.org/OAI/arXivRaw/"
NS = {"oai": OAI_NS, "raw": RAW_NS}

_WS = re.compile(r"\s+")
_OAI_ID_PREFIX = "oai:arXiv.org:"


class OaiError(RuntimeError):
    """OAI-PMH 回傳 <error>（noRecordsMatch 除外）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"OAI-PMH error {code}: {message}")
        self.code = code
        self.message = message


def normalize_ws(text: str | None) -> str:
    return _WS.sub(" ", text or "").strip()


def split_authors(raw: str) -> tuple[str, ...]:
    """把 arXivRaw 的作者字串切成名單。

    以逗號與 " and " 分隔，但括號內（常見為機構）不切。
    例："A. Smith (MIT, USA), B. Lee and C. Wu" → ("A. Smith (MIT, USA)", "B. Lee", "C. Wu")
    """
    text = normalize_ws(raw)
    if not text:
        return ()
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        if depth == 0:
            if ch == ",":
                parts.append("".join(buf))
                buf = []
                i += 1
                continue
            if text.startswith(" and ", i):
                parts.append("".join(buf))
                buf = []
                i += len(" and ")
                continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    cleaned = []
    for p in parts:
        name = p.strip()
        if name.lower().startswith("and "):
            name = name[4:].strip()
        if name:
            cleaned.append(name)
    return tuple(cleaned)


def _text(el: ET.Element, path: str) -> str | None:
    found = el.find(path, NS)
    if found is None or found.text is None:
        return None
    value = normalize_ws(found.text)
    return value or None


def _arxiv_id_from_identifier(identifier: str) -> str:
    return identifier.removeprefix(_OAI_ID_PREFIX)


def _parse_versions(raw: ET.Element) -> tuple[PaperVersion, ...]:
    versions: list[PaperVersion] = []
    for v in raw.findall("raw:version", NS):
        label = v.get("version", "")
        if not label.startswith("v"):
            continue
        date_text = _text(v, "raw:date")
        if date_text is None:
            continue
        versions.append(
            PaperVersion(
                version=int(label[1:]),
                submitted=parsedate_to_datetime(date_text),
                size=_text(v, "raw:size"),
            )
        )
    return tuple(sorted(versions, key=lambda x: x.version))


def _parse_record(record: ET.Element) -> Paper | DeletedRecord:
    header = record.find("oai:header", NS)
    if header is None:
        raise ValueError("record 缺少 header")
    identifier = _text(header, "oai:identifier") or ""
    datestamp = _text(header, "oai:datestamp") or ""
    arxiv_id = _arxiv_id_from_identifier(identifier)

    if header.get("status") == "deleted":
        return DeletedRecord(arxiv_id=arxiv_id, oai_datestamp=datestamp)

    raw = record.find("oai:metadata/raw:arXivRaw", NS)
    if raw is None:
        raise ValueError(f"{arxiv_id}: 缺少 arXivRaw metadata")

    versions = _parse_versions(raw)
    if not versions:
        raise ValueError(f"{arxiv_id}: 沒有版本資訊")

    authors_raw = _text(raw, "raw:authors") or ""
    return Paper(
        arxiv_id=_text(raw, "raw:id") or arxiv_id,
        title=_text(raw, "raw:title") or "",
        abstract=_text(raw, "raw:abstract") or "",
        authors=split_authors(authors_raw),
        authors_raw=authors_raw,
        categories=tuple((_text(raw, "raw:categories") or "").split()),
        versions=versions,
        oai_datestamp=datestamp,
        submitter=_text(raw, "raw:submitter"),
        comments=_text(raw, "raw:comments"),
        journal_ref=_text(raw, "raw:journal-ref"),
        doi=_text(raw, "raw:doi"),
        license=_text(raw, "raw:license"),
        set_specs=tuple(s.text.strip() for s in header.findall("oai:setSpec", NS) if s.text),
    )


_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)?"
    r"(?P<id>\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})"
    r"(?:v\d+)?(?:\.pdf)?/?$",
    re.IGNORECASE,
)


def normalize_arxiv_id(text: str) -> str:
    """把使用者輸入轉成不含版本號的 arXiv id。

    接受 "2306.02050"、"2306.02050v3"、"arXiv:2306.02050"、"https://arxiv.org/abs/2306.02050v2"、
    舊式 "cs/0112017"。格式不對就拋 ValueError。
    """
    m = _ARXIV_ID_RE.search(text.strip())
    if m is None:
        raise ValueError(f"看不懂的 arXiv id：{text!r}")
    return m.group("id")


def parse_get_record(xml: bytes | str) -> Paper | DeletedRecord:
    """解析 GetRecord 回應。找不到 id 等錯誤拋 OaiError（code=idDoesNotExist）。"""
    root = ET.fromstring(xml)
    error = root.find("oai:error", NS)
    if error is not None:
        raise OaiError(error.get("code", "unknown"), normalize_ws(error.text))
    record = root.find("oai:GetRecord/oai:record", NS)
    if record is None:
        raise ValueError("回應中沒有 GetRecord/record")
    return _parse_record(record)


def parse_list_records(xml: bytes | str) -> OaiPage:
    """解析一頁 ListRecords。noRecordsMatch 回傳空頁；其他 OAI error 拋 OaiError。"""
    root = ET.fromstring(xml)
    error = root.find("oai:error", NS)
    if error is not None:
        code = error.get("code", "unknown")
        if code == "noRecordsMatch":
            return OaiPage(papers=[], deleted=[], resumption_token=None)
        raise OaiError(code, normalize_ws(error.text))

    list_records = root.find("oai:ListRecords", NS)
    if list_records is None:
        raise ValueError("回應中沒有 ListRecords")

    papers: list[Paper] = []
    deleted: list[DeletedRecord] = []
    for record in list_records.findall("oai:record", NS):
        parsed = _parse_record(record)
        if isinstance(parsed, DeletedRecord):
            deleted.append(parsed)
        else:
            papers.append(parsed)

    token_el = list_records.find("oai:resumptionToken", NS)
    token = None
    size = None
    if token_el is not None:
        token = (token_el.text or "").strip() or None  # 空 token 代表最後一頁
        size_attr = token_el.get("completeListSize")
        size = int(size_attr) if size_attr and size_attr.isdigit() else None
    return OaiPage(papers=papers, deleted=deleted, resumption_token=token, complete_list_size=size)
