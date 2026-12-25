"""
embedding_service.py - store document chunks as embeddings in ChromaDB.

    chunk text --(nomic-embed-text via Ollama)--> [0.12, -0.03, ...]  (768 numbers)
                                                    |
                                     ChromaDB saves it in data/chroma_db/

Later, the question is embedded the same way and ChromaDB finds the chunks whose
numbers are closest = whose meaning is most similar. Everything stays on this VM.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

import config
from services import ollama_service
from services.pdf_service import Chunk

# nomic-embed-text works best when told whether a text is a document or a question.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH = 32  # how many chunks to embed per request


@dataclass
class Hit:
    text: str
    filename: str
    page: int
    distance: float  # 0 = same meaning ... 2 = opposite meaning

    @property
    def relevance(self) -> int:
        """Distance turned into an easy 0-100% score for the UI."""
        return max(0, min(100, round((1 - self.distance) * 100)))


_client = None


def _collection():
    """Open (or create) the ChromaDB collection stored on disk."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    # We always pass our own embeddings, so Chroma's built-in model is never used.
    return _client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def is_indexed(doc_id: str) -> bool:
    found = _collection().get(where={"doc_id": doc_id}, limit=1)
    return bool(found["ids"])


def add_document(doc_id: str, filename: str, chunks: list[Chunk], progress=None) -> int:
    """Embed every chunk and store it. Returns the number of chunks stored."""
    col = _collection()
    total = len(chunks)
    for start in range(0, total, BATCH):
        batch = chunks[start : start + BATCH]
        vectors = ollama_service.embed([DOC_PREFIX + c.text for c in batch])
        col.add(
            ids=[f"{doc_id}-{c.index}" for c in batch],
            embeddings=vectors,
            documents=[c.text for c in batch],
            metadatas=[
                {"doc_id": doc_id, "filename": filename, "page": c.page, "chunk": c.index}
                for c in batch
            ],
        )
        if progress:
            progress(min(start + BATCH, total), total)
    return total


def list_documents() -> list[dict]:
    """One entry per indexed document: filename, chunk count and page count."""
    data = _collection().get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for meta in data["metadatas"] or []:
        d = docs.setdefault(
            meta["doc_id"],
            {"doc_id": meta["doc_id"], "filename": meta["filename"], "chunks": 0, "pages": set()},
        )
        d["chunks"] += 1
        d["pages"].add(meta["page"])
    result = []
    for d in docs.values():
        d["pages"] = len(d["pages"])
        result.append(d)
    return sorted(result, key=lambda d: d["filename"].lower())


def count_chunks() -> int:
    return _collection().count()


def delete_document(doc_id: str) -> None:
    _collection().delete(where={"doc_id": doc_id})
    for f in config.UPLOAD_DIR.glob(f"{doc_id}_*"):
        f.unlink(missing_ok=True)


def search(question: str, k: int | None = None) -> list[Hit]:
    """Find the k chunks whose meaning is closest to the question."""
    col = _collection()
    if col.count() == 0:
        return []
    k = min(k or config.TOP_K, col.count())
    q_vec = ollama_service.embed([QUERY_PREFIX + question])[0]
    res = col.query(query_embeddings=[q_vec], n_results=k)
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(Hit(text=text, filename=meta["filename"], page=int(meta["page"]), distance=float(dist)))
    return hits
