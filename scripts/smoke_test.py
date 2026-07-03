"""Milestone-1 end-to-end check without the UI: ingest sample notes, then run
semantic queries against the vector store and print ranked results.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from secondbrain import config, db  # noqa: E402
from secondbrain.pipeline import ingest_text  # noqa: E402
from secondbrain.search import retrieve  # noqa: E402

db.init_db()
cfg = config.load_config()

SAMPLES = {
    "Budgeting tips": (
        "A good rule of thumb for saving money is the 50/30/20 rule: spend 50% "
        "of income on needs, 30% on wants, and put 20% into savings. Automating "
        "a transfer to a savings account on payday makes saving painless."
    ),
    "Machine learning notes": (
        "Gradient descent minimizes a loss function by repeatedly stepping in "
        "the direction of the negative gradient. The learning rate controls the "
        "step size; too large diverges, too small is slow."
    ),
    "Meeting notes": (
        "Professor Lee said the final project deadline is December 12, submitted "
        "via the course portal. Late submissions lose 10% per day."
    ),
}

print("--- Ingest ---")
for title, text in SAMPLES.items():
    result = ingest_text(title, text, "note", None, cfg)
    print(f"[{result.status}] {title}")

QUERIES = [
    "How should I split my income for savings?",
    "When is Professor Lee's deadline?",
    "what is quantum entanglement",  # expect low relevance -> "nothing on that"
]

print("\n--- Query (hybrid retrieval) ---")
for q in QUERIES:
    good = retrieve(q, cfg)
    print(f"\nQ: {q}")
    if not good:
        print("   -> no relevant content (correctly refusing to guess)")
        continue
    for h in good:
        rel = f"{h['relevance']:.2f}" if h.get("relevance") is not None else "kw  "
        print(f"   {rel}  [{h['matched']}]  {h['title']}: {h['text'][:60]}...")

print("\nStats:", db.stats())
print("Smoke test finished OK.")
