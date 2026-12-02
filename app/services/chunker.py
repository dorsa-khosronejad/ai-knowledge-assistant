import logging
from dataclasses import dataclass
from typing import List

from app.services.pdf_extractor import PageText

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    document: str
    page: int
    chunk_index: int  # position within the page
    text: str


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into overlapping pieces, preferring natural break points."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            # Look for a break in the last 40% of the window:
            # paragraph, then line, then sentence, then word.
            window_start = start + int(chunk_size * 0.6)
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, window_start, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # always move forward

    return chunks


def chunk_pages(pages: List[PageText], chunk_size: int, overlap: int) -> List[Chunk]:
    """Chunk each page separately so every chunk has exactly one page number."""
    chunks = []
    for page in pages:
        for i, piece in enumerate(split_text(page.text, chunk_size, overlap)):
            chunks.append(Chunk(page.document, page.page, i, piece))
    logger.info("Created %d chunks from %d pages", len(chunks), len(pages))
    return chunks
