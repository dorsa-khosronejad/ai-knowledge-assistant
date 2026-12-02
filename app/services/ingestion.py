import hashlib
import logging
from dataclasses import dataclass

from app.config import settings
from app.services import vector_store
from app.services.chunker import chunk_pages
from app.services.pdf_extractor import extract_pages

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    pages: int
    chunks: int
    already_indexed: bool


def index_pdf(pdf_bytes: bytes, filename: str) -> IngestResult:
    """Extract, chunk, embed and store a PDF. Idempotent: same bytes are indexed once."""
    doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    if vector_store.is_indexed(doc_id):
        logger.info("%s already indexed (doc_id=%s)", filename, doc_id)
        return IngestResult(doc_id, 0, 0, already_indexed=True)

    pages = extract_pages(pdf_bytes, filename)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    stored = vector_store.add_chunks(doc_id, chunks)
    return IngestResult(doc_id, len(pages), stored, already_indexed=False)
