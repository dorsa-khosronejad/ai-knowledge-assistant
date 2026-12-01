import fitz
import pytest

from app.services.pdf_extractor import PDFExtractionError, extract_pages


def make_pdf(page_texts: list[str]) -> bytes:
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_page_numbers_are_preserved():
    pdf = make_pdf(["First page text", "", "Third page text"])
    pages = extract_pages(pdf, "sample.pdf")
    assert [p.page for p in pages] == [1, 3]  # blank page 2 skipped
    assert pages[0].document == "sample.pdf"
    assert "Third page" in pages[1].text


def test_blank_pdf_returns_empty_list():
    assert extract_pages(make_pdf(["", ""]), "blank.pdf") == []


def test_invalid_file_raises():
    with pytest.raises(PDFExtractionError):
        extract_pages(b"this is not a pdf", "fake.pdf")
