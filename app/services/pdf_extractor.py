import logging
import re
from dataclasses import dataclass

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read."""


@dataclass(frozen=True)
class PageText:
    document: str
    page: int  # 1-based, matches what the user sees in a PDF viewer
    text: str


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_bytes: bytes, filename: str) -> list[PageText]:
    """Extract text page by page, preserving page numbers for citations."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFExtractionError(f"'{filename}' is not a valid PDF.") from exc

    with doc:
        if doc.needs_pass:
            raise PDFExtractionError(f"'{filename}' is password-protected.")

        pages = []
        for number, page in enumerate(doc, start=1):
            text = _clean(page.get_text("text"))
            if text:
                pages.append(PageText(filename, number, text))

        logger.info("Extracted %d/%d pages from %s", len(pages), len(doc), filename)
        return pages
