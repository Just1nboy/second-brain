"""Ingestion pipeline: extract -> dedupe -> chunk -> embed -> store."""

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import db, extract, store
from .chunker import chunk_text


@dataclass
class IngestResult:
    status: str  # "added" | "duplicate" | "empty" | "error"
    title: str
    detail: str = ""
    document_id: str | None = None


def ingest_text(title: str, text: str, source_type: str, source_path: str | None,
                cfg: dict) -> IngestResult:
    text = (text or "").strip()
    title = (title or "Untitled").strip() or "Untitled"
    if not text:
        return IngestResult("empty", title, "No text could be extracted.")
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    existing = db.find_by_hash(content_hash)
    if existing:
        return IngestResult(
            "duplicate", title,
            f'Identical content already in library as "{existing["title"]}".',
            existing["id"],
        )
    chunks = chunk_text(
        text,
        cfg.get("chunk_size_chars", 1600),
        cfg.get("chunk_overlap_chars", 200),
    )
    if not chunks:
        return IngestResult("empty", title)
    doc_id = uuid.uuid4().hex
    # Vectors first, SQLite second: if we crash in between, the document row
    # (and its dedupe hash) is absent, so re-ingesting retries cleanly; any
    # orphaned vectors are filtered out at query time.
    store.add_chunks(doc_id, title, chunks)
    db.add_document(doc_id, title, source_type, source_path, content_hash, text, chunks)
    return IngestResult("added", title, document_id=doc_id)


def ingest_file(path, cfg: dict) -> IngestResult:
    path = Path(path)
    try:
        title, text, source_type = extract.extract_from_file(path)
    except Exception as exc:
        return IngestResult("error", path.name, str(exc))
    result = ingest_text(title, text, source_type, str(path), cfg)
    if result.status in ("added", "duplicate"):
        stat = path.stat()
        db.record_file_seen(str(path), stat.st_mtime, stat.st_size, result.document_id)
    return result


def ingest_url(url: str, cfg: dict) -> IngestResult:
    try:
        title, text = extract.extract_from_url(url)
    except Exception as exc:
        return IngestResult("error", url, str(exc))
    return ingest_text(title, text, "url", url, cfg)


def delete_document(doc_id: str) -> None:
    store.delete_document(doc_id)
    db.delete_document(doc_id)


def scan_watch_folders(cfg: dict, progress_cb=None) -> list[IngestResult]:
    """Ingest new or changed supported files from the watched folders.

    Unchanged files (same path, mtime, and size as last scan) are skipped, so
    re-scans are cheap and incremental.
    """
    pending: list[Path] = []
    for folder in cfg.get("watch_folders", []):
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in extract.SUPPORTED_EXTS:
                stat = p.stat()
                if not db.file_seen_unchanged(str(p), stat.st_mtime, stat.st_size):
                    pending.append(p)
    results = []
    for i, p in enumerate(pending):
        if progress_cb:
            progress_cb(i, len(pending), p.name)
        results.append(ingest_file(p, cfg))
    return results
