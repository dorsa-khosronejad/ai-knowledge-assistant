import logging
from typing import List

from openai import OpenAI, OpenAIError

from app.config import settings
from app.services.errors import describe_openai_error

logger = logging.getLogger(__name__)

BATCH_SIZE = 100


class EmbeddingError(Exception):
    """Raised when embeddings cannot be created."""


def _client() -> OpenAI:
    if not settings.openai_api_key:
        raise EmbeddingError("OPENAI_API_KEY is missing. Add it to your .env file.")
    return OpenAI(api_key=settings.openai_api_key, timeout=60)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed texts in batches; returns one vector per input, in order."""
    if not texts:
        return []

    client = _client()
    vectors = []
    try:
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            response = client.embeddings.create(model=settings.embedding_model, input=batch)
            vectors.extend(item.embedding for item in response.data)
    except OpenAIError as exc:
        logger.exception("OpenAI embedding request failed")
        raise EmbeddingError(describe_openai_error(exc)) from exc

    logger.info("Embedded %d texts", len(vectors))
    return vectors
