# Second Brain - Personal Knowledge Assistant

[![CI](https://github.com/Just1nboy/second-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/Just1nboy/second-brain/actions/workflows/ci.yml)

A private desktop app that ingests everything you read, write, and save -
notes, PDFs, articles - and lets you ask it questions in plain English,
getting answers grounded in **your own material** with citations back to the
source.

Built with Python + Streamlit + ChromaDB (RAG: chunk → embed → hybrid
retrieve → cited answer), wrapped in a native window with pywebview.
Retrieval quality is **measured, not assumed** - see
[Retrieval quality](#retrieval-quality-measured) below.

## Quick start

```powershell
# 1. Create the environment (once)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run as a desktop app
.venv\Scripts\python.exe desktop.py
```

Or just double-click **`Second Brain.bat`** - it opens the app in its own
window with no console. To pin it: right-click the .bat → *Send to* →
*Desktop (create shortcut)*.

The app can also run in a browser (handy for development):
`.venv\Scripts\python.exe -m streamlit run app.py` → http://localhost:8501

> The first ingest downloads a small (~80 MB) local embedding model once;
> after that, indexing and search are fully offline.

## Features

- **Ingestion** - .txt/.md/.pdf files (drag & drop), pasted text, article
  URLs, and watched folders that auto-ingest new files on startup or on
  demand. Duplicate content is detected by hash and skipped. Re-scans are
  incremental (only new/changed files are processed).
- **Hybrid retrieval** - every question runs through *both* local semantic
  search (ChromaDB, cosine) and BM25 keyword search (SQLite FTS5), fused with
  **Reciprocal Rank Fusion**. Vector search catches paraphrases; BM25 catches
  exact names, codes, and rare terms; RRF combines the rankings without score
  calibration. Toggleable in Settings, and measured by the eval harness.
- **Conversational Ask** - a multi-turn chat. Follow-ups like *"what about
  the second one?"* are **rewritten into standalone queries** using the
  conversation history before retrieval (the failure mode that breaks naive
  chat-over-docs). Answers stream token-by-token with numbered citations;
  clicking a citation opens the source document with the exact passage
  highlighted. When nothing relevant exists, the app says so plainly.
- **Citation verification** - after each answer, the `[n]` markers are parsed
  and checked: citations pointing at sources that don't exist are flagged as
  suspect, and claim-length sentences with no citation at all are listed.
- **Passages mode** - semantic search that returns ranked passages without an
  LLM (works with zero configuration and zero cost).
- **Library** - browse, keyword-search, rename, tag, and delete documents
  (deleting also removes their vectors and FTS entries).
- **Insights** - observability over your own usage: answer rate, retrieval
  latency p50/p95, LLM answer latency, questions per day, and most-asked
  topics, all computed from the local query log.
- **Settings** - choose the LLM provider (Claude API / Ollama / none), tune
  chunk size, overlap, top-K, relevance threshold, hybrid search, and query
  rewriting, and export the whole knowledge base as a zip backup.

## Privacy & cost

- Embeddings are computed **locally** (MiniLM via ChromaDB); documents never
  leave your machine for indexing or search.
- Only the handful of passages relevant to a question are sent to the LLM -
  and only if you use the Claude API. Choose **Ollama** or **None** in
  Settings for a fully local, zero-cost setup.
- The Anthropic API key is stored in the **Windows Credential Manager** (OS
  keychain) via `keyring`, or read from the `ANTHROPIC_API_KEY` environment
  variable - never in a plaintext file in the repo.

## Retrieval quality, measured

`scripts/eval.py` ingests a golden corpus (10 documents, 18 questions with
known expected sources - half paraphrase-style, half exact-identifier) into a
throwaway index and scores each retrieval mode on recall@k, MRR, and
hit-rate:

| mode | recall@1 | recall@3 | recall@5 | MRR | hit@5 |
|---|---|---|---|---|---|
| vector | 0.89 | 1.00 | 1.00 | 0.97 | 1.00 |
| keyword (BM25) | 0.89 | 0.92 | 0.92 | 0.92 | 0.94 |
| **hybrid (RRF)** | **0.92** | 0.97 | **1.00** | **0.97** | **1.00** |

The breakdown by question type shows *why* hybrid wins: on exact-identifier
questions ("what does exit code 137 mean?") vector search misses the top
spot 12% of the time while BM25 and hybrid score a perfect recall@1 = 1.00;
on paraphrase questions ("why did my container keep restarting?") BM25 drops
to 0.80 recall@1 while hybrid stays near vector's 0.90. Hybrid gets the best
of both. Full tables land in `scripts/eval_results.md`:

```powershell
.venv\Scripts\python.exe scripts\eval.py                 # fresh temp index
.venv\Scripts\python.exe scripts\eval.py --ks 1 3 5 10   # more cutoffs
.venv\Scripts\python.exe scripts\eval.py --data-dir .eval-cache  # reuse embeddings
```

## Project layout

```
desktop.py             Native-window launcher (starts the engine, opens the app)
Second Brain.bat       Double-click launcher (no console window)
app.py                 Streamlit entry point (navigation, sidebar, auto-scan)
secondbrain/
  config.py            Paths, settings persistence, API-key storage
  db.py                SQLite metadata store + FTS5/BM25 index + query log
  extract.py           Text extraction: txt/md, PDF, URL (pluggable)
  chunker.py           Overlapping chunking with natural-boundary cuts
  store.py             ChromaDB vector store (persistent, cosine similarity)
  search.py            Hybrid retrieval: vector + BM25 fused with RRF
  citations.py         Post-generation citation verification
  llm.py               Grounded, cited answers + follow-up query rewriting
  pipeline.py          Ingest orchestration: extract → dedupe → chunk → store
ui/
  ask.py  library.py  add.py  insights.py  settings.py
tests/                 Unit tests: chunker, dedupe, RRF, FTS5, citations
scripts/
  eval.py              Retrieval-quality harness (recall@k, MRR, hit-rate)
  eval_dataset.json    Golden question → expected-source pairs
  smoke_test.py        CLI end-to-end check (no UI needed)
.github/workflows/     CI: pytest on every push
data/                  Created at runtime: SQLite DB, Chroma index, uploads
```

## How a query works

1. In a conversation, a follow-up question is first rewritten into a
   standalone query using the chat history (so "what about the second one?"
   becomes something searchable).
2. The query runs through both local semantic search and BM25 keyword
   search; the two rankings are fused with Reciprocal Rank Fusion.
3. Hits with neither sufficient vector relevance nor a keyword match are
   dropped; if none survive, the app answers "I don't have anything on that."
4. The surviving passages are numbered and given to the LLM with a prompt
   that forbids outside knowledge and requires inline citations like `[1]`.
5. The answer streams in, then its citations are verified: out-of-range
   markers are flagged as suspect and uncited claim sentences are listed.
6. Each numbered source expands to the passage and links to the full
   document with the passage highlighted.

## Tests & CI

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q          # 30 unit tests, < 1 s
```

Unit tests cover the chunker (offsets, overlap, boundary cuts), ingest
dedupe, RRF fusion math, FTS5 search (ranking, sanitisation, stopwords,
delete-sync), and citation verification. They run against a throwaway data
directory and a stubbed vector store, so they're fast and fully offline -
the same suite runs in GitHub Actions on every push
(`.github/workflows/ci.yml`). End-to-end paths (embedding, retrieval,
desktop launcher) are covered by the smoke tests:

```powershell
# RAG pipeline end-to-end (ingest → hybrid retrieval, no UI)
.venv\Scripts\python.exe scripts\smoke_test.py

# Desktop launcher self-test (starts and stops the engine, no window)
.venv\Scripts\python.exe desktop.py --smoke
```

## Roadmap

OCR for screenshots · browser extension · date/source filters · tags &
collections · cross-encoder reranking of the fused top-N (the eval harness
is ready to measure it).
