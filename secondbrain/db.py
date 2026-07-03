"""SQLite metadata store: documents, chunks, FTS5 index, seen files, query log."""

import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime

from .config import DB_PATH, ensure_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_path TEXT,
    date_added TEXT NOT NULL,
    tags TEXT DEFAULT '',
    content_hash TEXT UNIQUE NOT NULL,
    num_chunks INTEGER DEFAULT 0,
    raw_text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER,
    char_end INTEGER
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS files_seen (
    path TEXT PRIMARY KEY,
    mtime REAL,
    size INTEGER,
    document_id TEXT
);
CREATE TABLE IF NOT EXISTS query_log (
    id TEXT PRIMARY KEY,
    question TEXT,
    answer TEXT,
    timestamp TEXT
);
"""

# BM25 keyword index over chunk text, kept in sync with the chunks table by
# triggers (chunks are immutable, so insert/delete cover every case). Applied
# as a migration so existing databases pick it up and backfill via 'rebuild'.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid'
);
CREATE TRIGGER chunks_fts_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER chunks_fts_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild');
"""

QUERY_LOG_METRIC_COLUMNS = [
    ("mode", "TEXT"),            # answer | passages
    ("num_hits", "INTEGER"),     # passages that survived the relevance gate
    ("top_relevance", "REAL"),   # best vector relevance among the hits
    ("retrieval_ms", "REAL"),
    ("answer_ms", "REAL"),
    ("answered", "INTEGER"),     # 0 = "library has nothing on this" / LLM failed
]


@contextmanager
def get_conn():
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)


def _migrate(conn) -> None:
    fts_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
    ).fetchone()
    if not fts_exists:
        conn.executescript(FTS_SCHEMA)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(query_log)")}
    for name, decl in QUERY_LOG_METRIC_COLUMNS:
        if name not in existing:
            conn.execute(f"ALTER TABLE query_log ADD COLUMN {name} {decl}")


# --- documents -------------------------------------------------------------

def find_by_hash(content_hash: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        return dict(row) if row else None


def add_document(doc_id, title, source_type, source_path, content_hash, raw_text, chunks) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO documents (id, title, source_type, source_path, date_added,"
            " content_hash, num_chunks, raw_text) VALUES (?,?,?,?,?,?,?,?)",
            (
                doc_id,
                title,
                source_type,
                source_path,
                datetime.now().isoformat(timespec="seconds"),
                content_hash,
                len(chunks),
                raw_text,
            ),
        )
        conn.executemany(
            "INSERT INTO chunks (id, document_id, position, text, char_start, char_end)"
            " VALUES (?,?,?,?,?,?)",
            [
                (f"{doc_id}:{c['position']}", doc_id, c["position"], c["text"],
                 c["char_start"], c["char_end"])
                for c in chunks
            ],
        )


def list_documents() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, source_type, source_path, date_added, tags, num_chunks"
            " FROM documents ORDER BY date_added DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def recent_documents(n: int = 5) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, source_type FROM documents ORDER BY date_added DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_document(doc_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None


def get_chunk(doc_id: str, position: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? AND position = ?",
            (doc_id, position),
        ).fetchone()
        return dict(row) if row else None


def delete_document(doc_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM files_seen WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def rename_document(doc_id: str, title: str) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE documents SET title = ? WHERE id = ?", (title, doc_id))


def set_tags(doc_id: str, tags: str) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE documents SET tags = ? WHERE id = ?", (tags, doc_id))


# --- BM25 keyword search (half of hybrid retrieval) --------------------------

# Question words carry no lexical signal and would match nearly every chunk
# (FTS5's default tokenizer keeps stopwords), defeating the "library has
# nothing on this" refusal. Strip them before building the MATCH expression.
STOPWORDS = frozenset(
    "a about an and are as at be but by can could did do does for from had has "
    "have how i if in is it its me my of on or our so tell that the their them "
    "then there these they this to was we were what when where which who why "
    "will with would you your".split()
)


def fts_match_expression(query: str) -> str:
    """Reduce free text to a safe FTS5 MATCH expression: quoted content terms
    OR'ed together, so user punctuation can never cause a syntax error and
    BM25 still ranks multi-term matches higher."""
    terms = [t for t in re.findall(r"\w+", query.lower()) if t not in STOPWORDS]
    return " OR ".join(f'"{t}"' for t in terms)


def fts_search(query: str, limit: int = 20) -> list[dict]:
    """Chunks ranked by BM25 against the content words of the query."""
    match = fts_match_expression(query)
    if not match:
        return []
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT c.id AS chunk_id, c.document_id, c.position, c.text,
                      d.title, bm25(chunks_fts) AS bm25_score
               FROM chunks_fts
               JOIN chunks c ON c.rowid = chunks_fts.rowid
               JOIN documents d ON d.id = c.document_id
               WHERE chunks_fts MATCH ?
               ORDER BY bm25_score LIMIT ?""",
            (match, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# --- keyword search (fallback alongside semantic search) --------------------

def keyword_search(query: str, limit: int = 25) -> list[dict]:
    like = f"%{query}%"
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT c.id AS chunk_id, c.document_id, c.position, c.text, d.title
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.text LIKE ? OR d.title LIKE ?
               ORDER BY d.date_added DESC LIMIT ?""",
            (like, like, limit),
        ).fetchall()
    results = []
    for r in rows:
        text = r["text"]
        idx = text.lower().find(query.lower())
        if idx < 0:
            snippet = text[:220] + ("…" if len(text) > 220 else "")
        else:
            start = max(0, idx - 80)
            end = min(len(text), start + 220)
            snippet = ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "position": r["position"],
                "title": r["title"],
                "snippet": snippet,
            }
        )
    return results


# --- watched-folder bookkeeping ---------------------------------------------

def file_seen_unchanged(path: str, mtime: float, size: int) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT mtime, size FROM files_seen WHERE path = ?", (path,)).fetchone()
        return bool(row) and row["mtime"] == mtime and row["size"] == size


def record_file_seen(path: str, mtime: float, size: int, document_id: str | None) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO files_seen (path, mtime, size, document_id) VALUES (?,?,?,?)"
            " ON CONFLICT(path) DO UPDATE SET mtime = excluded.mtime,"
            " size = excluded.size, document_id = excluded.document_id",
            (path, mtime, size, document_id),
        )


# --- misc --------------------------------------------------------------------

def log_query(question: str, answer: str, *, mode: str = "answer",
              num_hits: int = 0, top_relevance: float | None = None,
              retrieval_ms: float | None = None, answer_ms: float | None = None,
              answered: bool = True) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO query_log (id, question, answer, timestamp, mode,"
            " num_hits, top_relevance, retrieval_ms, answer_ms, answered)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, question, answer,
             datetime.now().isoformat(timespec="seconds"), mode, num_hits,
             top_relevance, retrieval_ms, answer_ms, int(answered)),
        )


def query_log_rows(limit: int = 1000) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM query_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def stats() -> dict:
    with get_conn() as conn:
        docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    return {"documents": docs, "chunks": chunks}
