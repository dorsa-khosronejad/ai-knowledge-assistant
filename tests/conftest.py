"""Shared fixtures. Nothing here calls OpenAI: embeddings and the LLM are faked."""
import hashlib
import math
import re
import uuid

import chromadb
import pytest

from app.services import vector_store
from scripts.make_sample_docs import generate

DIM = 512
STOPWORDS = {
    "a", "an", "the", "is", "are", "of", "to", "and", "or", "in", "on", "for", "do", "does",
    "i", "my", "me", "what", "how", "can", "must", "be", "it", "at", "by", "with", "from",
}


def fake_embed_texts(texts):
    """Deterministic bag-of-words embedding: similar wording gives similar vectors."""
    vectors = []
    for text in texts:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in STOPWORDS:
                continue
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0], norm = 1.0, 1.0
        vectors.append([x / norm for x in vec])
    return vectors


@pytest.fixture
def store(monkeypatch):
    """An empty in-memory vector store that uses the fake embedder."""
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name="t_" + uuid.uuid4().hex, metadata={"hnsw:space": "cosine"}
    )
    monkeypatch.setattr(vector_store, "_collection", lambda: collection)
    monkeypatch.setattr(vector_store, "embed_texts", fake_embed_texts)
    return collection


@pytest.fixture(scope="session")
def sample_pdfs(tmp_path_factory):
    paths = generate(tmp_path_factory.mktemp("sample_docs"))
    return {p.name: p for p in paths}
