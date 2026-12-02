import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List

import chromadb

from app.config import settings
from app.services.chunker import Chunk
from app.services.embeddings import embed_texts

logger = logging.getLogger(__name__)

COLLECTION_NAME = "documents"


@dataclass(frozen=True)
class RetrievedChunk:
    document: str
    page: int
    text: str
    score: float  # cosine similarity: higher = more similar


@lru_cache(maxsize=1)
def _collection():
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def is_indexed(doc_id: str) -> bool:
    found = _collection().get(where={"doc_id": doc_id}, limit=1)
    return len(found["ids"]) > 0


def add_chunks(doc_id: str, chunks: List[Chunk]) -> int:
    """Embed and store chunks. Safe to call twice (upsert by chunk id)."""
    if not chunks:
        return 0
    vectors = embed_texts([c.text for c in chunks])
    _collection().upsert(
        ids=[f"{doc_id}:{c.page}:{c.chunk_index}" for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "doc_id": doc_id,
                "document": c.document,
                "page": c.page,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ],
    )
    logger.info("Stored %d chunks for doc_id=%s", len(chunks), doc_id)
    return len(chunks)


def search(question: str, k: int) -> List[RetrievedChunk]:
    collection = _collection()
    total = collection.count()
    if total == 0:
        return []
    query_vector = embed_texts([question])[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )
    return [
        RetrievedChunk(
            document=meta["document"],
            page=int(meta["page"]),
            text=text,
            score=1.0 - float(distance),
        )
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def list_documents() -> Dict[str, Dict]:
    """Return {doc_id: {"document": name, "chunks": count}}."""
    data = _collection().get(include=["metadatas"])
    docs: Dict[str, Dict] = {}
    for meta in data["metadatas"]:
        entry = docs.setdefault(meta["doc_id"], {"document": meta["document"], "chunks": 0})
        entry["chunks"] += 1
    return docs


def delete_document(doc_id: str) -> None:
    _collection().delete(where={"doc_id": doc_id})
    logger.info("Deleted doc_id=%s", doc_id)
