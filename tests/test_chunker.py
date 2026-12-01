import pytest

from app.services.chunker import chunk_pages, split_text
from app.services.pdf_extractor import PageText


def test_short_text_is_one_chunk():
    assert split_text("Hello world", 100, 20) == ["Hello world"]


def test_empty_text_returns_nothing():
    assert split_text("   ", 100, 20) == []


def test_chunks_respect_max_size():
    text = ("This is a sentence. " * 200).strip()
    chunks = split_text(text, 300, 50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_overlap_shares_text_between_neighbours():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = split_text(text, 200, 50)
    assert len(chunks) > 2
    tail = chunks[0].split()[-1]
    assert tail in chunks[1]


def test_no_text_is_lost():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = split_text(text, 200, 50)
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(300))


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("abc", 100, 100)


def test_chunks_keep_document_and_page():
    pages = [
        PageText("a.pdf", 1, "Short page."),
        PageText("a.pdf", 7, "Long text. " * 200),
    ]
    chunks = chunk_pages(pages, 300, 50)
    assert chunks[0].page == 1 and chunks[0].document == "a.pdf"
    assert all(c.page == 7 for c in chunks[1:])
