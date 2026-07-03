"""RRF fusion math and the FTS5/BM25 keyword side of hybrid retrieval.

Pure-vector paths need the embedding model, so they are exercised by
scripts/smoke_test.py and scripts/eval.py rather than unit tests.
"""

import uuid

from secondbrain import db
from secondbrain.search import rrf_fuse


def _add_doc(title: str, chunks: list[str]) -> str:
    doc_id = uuid.uuid4().hex
    db.add_document(
        doc_id, title, "note", None, uuid.uuid4().hex, " ".join(chunks),
        [
            {"position": i, "text": t, "char_start": 0, "char_end": len(t)}
            for i, t in enumerate(chunks)
        ],
    )
    return doc_id


# --- RRF ---------------------------------------------------------------------

def test_rrf_item_in_both_lists_beats_single_list_items():
    scores = rrf_fuse([["a", "b", "c"], ["b", "d"]])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["d"]


def test_rrf_respects_rank_within_a_list():
    scores = rrf_fuse([["first", "second", "third"]])
    assert scores["first"] > scores["second"] > scores["third"]


def test_rrf_scores_match_the_formula():
    scores = rrf_fuse([["a"], ["a"]], k=60)
    assert abs(scores["a"] - 2 / 61) < 1e-12


def test_rrf_empty_input():
    assert rrf_fuse([]) == {}
    assert rrf_fuse([[], []]) == {}


# --- FTS5 keyword search -------------------------------------------------------

def test_fts_finds_exact_terms():
    _add_doc("Postgres notes", ["Run VACUUM ANALYZE after bulk deletes in PostgreSQL."])
    _add_doc("Budget notes", ["The 50/30/20 rule splits income into needs and wants."])
    hits = db.fts_search("postgresql vacuum")
    assert len(hits) == 1
    assert hits[0]["title"] == "Postgres notes"


def test_fts_ranks_multi_term_matches_first():
    _add_doc("Both terms", ["gradient descent minimizes the loss function"])
    _add_doc("One term", ["a gradient of colors in the design"])
    hits = db.fts_search("gradient descent")
    assert hits[0]["title"] == "Both terms"


def test_fts_punctuation_cannot_break_the_query():
    _add_doc("Notes", ["plain text content"])
    # FTS5 operators and stray quotes must be neutralised, not crash.
    assert db.fts_search('AND OR NOT "unbalanced ( * text:') is not None


def test_stopword_only_query_returns_nothing():
    _add_doc("Notes", ["what is this about and where does it go"])
    assert db.fts_search("what is the") == []
    assert db.fts_match_expression("what is the") == ""


def test_deleting_a_document_removes_it_from_fts():
    doc_id = _add_doc("Doomed", ["zephyr quixotic banana"])
    assert db.fts_search("zephyr")
    db.delete_document(doc_id)
    assert db.fts_search("zephyr") == []
