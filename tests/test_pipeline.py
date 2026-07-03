"""Ingest pipeline: dedupe, empty handling, and chunk persistence. The vector
store is stubbed out so tests stay fast and offline."""

import pytest

from secondbrain import config, db, pipeline


@pytest.fixture(autouse=True)
def stub_vector_store(monkeypatch):
    added = []
    monkeypatch.setattr(pipeline.store, "add_chunks",
                        lambda doc_id, title, chunks: added.append((doc_id, len(chunks))))
    monkeypatch.setattr(pipeline.store, "delete_document", lambda doc_id: None)
    return added


CFG = dict(config.DEFAULTS)


def test_ingest_adds_document_and_chunks():
    result = pipeline.ingest_text("Note", "Some meaningful content here.", "note", None, CFG)
    assert result.status == "added"
    assert result.document_id
    doc = db.get_document(result.document_id)
    assert doc["title"] == "Note"
    assert doc["num_chunks"] == 1


def test_identical_content_is_deduplicated():
    text = "Exactly the same content, saved twice."
    first = pipeline.ingest_text("Original", text, "note", None, CFG)
    second = pipeline.ingest_text("Copy", text, "note", None, CFG)
    assert first.status == "added"
    assert second.status == "duplicate"
    assert second.document_id == first.document_id
    assert "Original" in second.detail
    assert db.stats()["documents"] == 1


def test_different_content_is_not_deduplicated():
    pipeline.ingest_text("A", "First unique note.", "note", None, CFG)
    result = pipeline.ingest_text("B", "Second unique note.", "note", None, CFG)
    assert result.status == "added"
    assert db.stats()["documents"] == 2


def test_empty_and_whitespace_text_is_rejected():
    assert pipeline.ingest_text("T", "", "note", None, CFG).status == "empty"
    assert pipeline.ingest_text("T", "   \n ", "note", None, CFG).status == "empty"


def test_untitled_fallback():
    result = pipeline.ingest_text("  ", "content", "note", None, CFG)
    assert result.title == "Untitled"


def test_vector_store_receives_the_chunks(stub_vector_store):
    pipeline.ingest_text("Note", "Some content worth embedding.", "note", None, CFG)
    assert len(stub_vector_store) == 1
    doc_id, n_chunks = stub_vector_store[0]
    assert n_chunks == 1


def test_delete_document_removes_metadata():
    result = pipeline.ingest_text("Note", "Content to be deleted.", "note", None, CFG)
    pipeline.delete_document(result.document_id)
    assert db.get_document(result.document_id) is None
    assert db.stats() == {"documents": 0, "chunks": 0}
