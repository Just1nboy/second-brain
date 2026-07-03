"""Hybrid retrieval: semantic (vector) search + BM25 keyword search, fused
with Reciprocal Rank Fusion (RRF).

Vector search finds paraphrases ("how should I split my income" -> the
50/30/20 note) but misses exact identifiers; BM25 nails identifiers (error
codes, names, acronyms) but misses paraphrases. RRF combines the two rankings
without needing to calibrate their incomparable scores: each list contributes
1 / (k + rank) per item, so anything ranked well by either - and especially
by both - rises to the top. scripts/eval.py measures the lift.
"""

from . import db, store

RRF_K = 60  # standard constant from Cormack et al. 2009; softens top-rank dominance


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists into {id: score}, higher is better."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def hybrid_rank(question: str, pool: int = 20) -> list[dict]:
    """All candidate chunks for a question, RRF-ranked, no relevance gate.

    Each hit carries `matched`: "vector", "keyword", or "vector+keyword".
    Keyword-only hits have relevance=None (cosine similarity was never
    computed for them).
    """
    vector_hits = [
        h for h in store.query(question, top_k=pool)
        if db.get_document(h["document_id"])
    ]
    keyword_hits = db.fts_search(question, limit=pool)

    by_id: dict[str, dict] = {}
    for h in vector_hits:
        by_id[h["chunk_id"]] = {**h, "matched": "vector"}
    for h in keyword_hits:
        if h["chunk_id"] in by_id:
            by_id[h["chunk_id"]]["matched"] = "vector+keyword"
        else:
            by_id[h["chunk_id"]] = {
                "chunk_id": h["chunk_id"],
                "document_id": h["document_id"],
                "position": h["position"],
                "title": h["title"],
                "text": h["text"],
                "relevance": None,
                "matched": "keyword",
            }

    fused = rrf_fuse(
        [[h["chunk_id"] for h in vector_hits],
         [h["chunk_id"] for h in keyword_hits]]
    )
    ranked = sorted(by_id.values(), key=lambda h: fused[h["chunk_id"]], reverse=True)
    for hit in ranked:
        hit["rrf_score"] = fused[hit["chunk_id"]]
    return ranked


def retrieve(question: str, cfg: dict) -> list[dict]:
    """Top passages for a question, honouring the config's retrieval settings.

    A hit survives the relevance gate if its vector relevance clears the
    threshold OR it matched on keywords (lexical evidence that the exact
    terms appear in the library). If nothing survives, the caller shows the
    "library has nothing on this" refusal.
    """
    top_k = cfg.get("top_k", 6)
    threshold = cfg.get("relevance_threshold", 0.25)

    if not cfg.get("hybrid_search", True):
        hits = [
            {**h, "matched": "vector"}
            for h in store.query(question, top_k=top_k)
            if db.get_document(h["document_id"])
        ]
        return [h for h in hits if h["relevance"] >= threshold]

    pool = max(top_k * 3, 12)
    ranked = hybrid_rank(question, pool=pool)
    good = [
        h for h in ranked
        if (h["relevance"] is not None and h["relevance"] >= threshold)
        or "keyword" in h["matched"]
    ]
    return good[:top_k]
