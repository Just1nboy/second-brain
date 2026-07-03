"""Retrieval-quality evaluation harness.

Ingests a golden corpus (scripts/eval_dataset.json) into a throwaway data
directory, runs every question through three retrieval modes - vector-only,
BM25 keyword-only, and hybrid (RRF fusion) - and reports recall@k, MRR, and
hit-rate for each, plus a breakdown by question type (paraphrase questions
favour vector search; exact-identifier questions favour BM25; hybrid should
win overall).

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\eval.py
    .venv\\Scripts\\python.exe scripts\\eval.py --ks 1 3 5 10 --pool 20
    .venv\\Scripts\\python.exe scripts\\eval.py --data-dir .eval-cache   # reuse embeddings

Results are printed and also written to scripts/eval_results.md.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset.json"
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.md"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5],
                        help="k values for recall@k / hit@k (default: 1 3 5)")
    parser.add_argument("--pool", type=int, default=20,
                        help="candidate chunks fetched per mode before ranking")
    parser.add_argument("--data-dir", default=None,
                        help="reusable data directory (default: fresh temp dir); "
                             "reusing one skips re-embedding the corpus")
    return parser.parse_args()


def doc_ranking(hits: list[dict]) -> list[str]:
    """Collapse a chunk ranking into a document-title ranking (first appearance)."""
    seen: list[str] = []
    for hit in hits:
        if hit["title"] not in seen:
            seen.append(hit["title"])
    return seen


def evaluate(ranked_docs: list[str], expected: list[str], ks: list[int]) -> dict:
    row = {}
    for k in ks:
        top = ranked_docs[:k]
        row[f"recall@{k}"] = sum(1 for e in expected if e in top) / len(expected)
        row[f"hit@{k}"] = 1.0 if any(e in top for e in expected) else 0.0
    rank = next((i + 1 for i, d in enumerate(ranked_docs) if d in expected), None)
    row["mrr"] = 1.0 / rank if rank else 0.0
    return row


def aggregate(rows: list[dict]) -> dict:
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def format_table(results: dict[str, dict], ks: list[int]) -> str:
    columns = [f"recall@{k}" for k in ks] + ["mrr"] + [f"hit@{max(ks)}"]
    header = f"| mode | {' | '.join(columns)} |"
    divider = "|" + "---|" * (len(columns) + 1)
    lines = [header, divider]
    for mode, agg in results.items():
        cells = " | ".join(f"{agg[c]:.2f}" for c in columns)
        lines.append(f"| {mode} | {cells} |")
    return "\n".join(lines)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    args = parse_args()

    data_dir = args.data_dir or tempfile.mkdtemp(prefix="secondbrain-eval-")
    os.environ["SECONDBRAIN_DATA_DIR"] = str(Path(data_dir).resolve())
    sys.path.insert(0, str(PROJECT_ROOT))

    # Imported only after the data-dir override so the harness can never
    # touch the real library in data/.
    from secondbrain import config, db, store  # noqa: E402
    from secondbrain.pipeline import ingest_text  # noqa: E402
    from secondbrain.search import hybrid_rank  # noqa: E402

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    titles = {d["title"] for d in dataset["documents"]}
    for q in dataset["questions"]:
        missing = [e for e in q["expected"] if e not in titles]
        assert not missing, f"question expects unknown document(s): {missing}"

    db.init_db()
    cfg = config.load_config()
    print(f"Data dir: {data_dir}")
    print("Ingesting corpus (embeddings run locally; first run downloads the model)…")
    for doc in dataset["documents"]:
        result = ingest_text(doc["title"], doc["text"], "note", None, cfg)
        print(f"  [{result.status}] {doc['title']}")

    modes = {
        "vector": lambda q: store.query(q, top_k=args.pool),
        "keyword": lambda q: db.fts_search(q, limit=args.pool),
        "hybrid": lambda q: hybrid_rank(q, pool=args.pool),
    }

    questions = dataset["questions"]
    per_mode: dict[str, list[dict]] = {}
    per_mode_by_type: dict[str, dict[str, list[dict]]] = {}
    for mode, rank_fn in modes.items():
        rows = []
        by_type: dict[str, list[dict]] = {}
        for q in questions:
            ranked = doc_ranking(rank_fn(q["question"]))
            row = evaluate(ranked, q["expected"], args.ks)
            rows.append(row)
            by_type.setdefault(q["type"], []).append(row)
        per_mode[mode] = rows
        per_mode_by_type[mode] = by_type

    overall = {mode: aggregate(rows) for mode, rows in per_mode.items()}
    q_types = sorted({q["type"] for q in questions})

    title = (
        f"Retrieval evaluation - {len(dataset['documents'])} documents, "
        f"{len(questions)} questions (pool={args.pool})"
    )
    sections = [f"# {title}", "", "## Overall", "", format_table(overall, args.ks)]
    for q_type in q_types:
        results = {
            mode: aggregate(per_mode_by_type[mode][q_type]) for mode in modes
        }
        n = len(per_mode_by_type["vector"][q_type])
        sections += ["", f"## {q_type.capitalize()} questions ({n})", "",
                     format_table(results, args.ks)]
    report = "\n".join(sections) + "\n"

    print("\n" + report)
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(f"Written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
