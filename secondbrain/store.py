"""Vector store: ChromaDB persisted to disk, with local ONNX MiniLM embeddings.

Embeddings are computed locally by Chroma's default embedding function -
documents never leave the machine for indexing or search.
"""

from .config import CHROMA_DIR, ensure_dirs

COLLECTION = "second_brain"

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        import chromadb  # deferred: keeps non-vector code paths import-light

        ensure_dirs()
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )
    return _collection


def add_chunks(document_id: str, title: str, chunks: list[dict]) -> None:
    col = get_collection()
    col.add(
        ids=[f"{document_id}:{c['position']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[
            {"document_id": document_id, "position": c["position"], "title": title}
            for c in chunks
        ],
    )


def delete_document(document_id: str) -> None:
    get_collection().delete(where={"document_id": document_id})


def query(text: str, top_k: int = 6) -> list[dict]:
    col = get_collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(query_texts=[text], n_results=min(top_k, total))
    hits = []
    for i in range(len(res["ids"][0])):
        meta = res["metadatas"][0][i]
        distance = res["distances"][0][i]
        hits.append(
            {
                "chunk_id": res["ids"][0][i],
                "document_id": meta["document_id"],
                "position": meta["position"],
                "title": meta.get("title", ""),
                "text": res["documents"][0][i],
                "distance": distance,
                "relevance": max(0.0, 1.0 - distance),
            }
        )
    return hits
