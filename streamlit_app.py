from pathlib import Path

import streamlit as st

from app.config import settings
from app.logging_config import setup_logging
from app.services.pdf_extractor import PDFExtractionError, extract_pages

setup_logging()
settings.upload_dir.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚")
st.title("📚 AI Knowledge Assistant")
st.caption("Upload PDFs, then ask questions about them.")


@st.cache_data(show_spinner="Extracting text...")
def cached_extract(pdf_bytes: bytes, filename: str):
    return extract_pages(pdf_bytes, filename)


uploaded_files = st.file_uploader(
    "Upload PDF documents", type="pdf", accept_multiple_files=True
)

for uploaded in uploaded_files or []:
    filename = Path(uploaded.name).name  # strip any path components
    size_mb = uploaded.size / (1024 * 1024)

    if size_mb > settings.max_upload_mb:
        st.error(f"{filename}: {size_mb:.1f} MB exceeds the {settings.max_upload_mb} MB limit.")
        continue

    pdf_bytes = uploaded.getvalue()

    try:
        pages = cached_extract(pdf_bytes, filename)
    except PDFExtractionError as exc:
        st.error(str(exc))
        continue

    if not pages:
        st.warning(f"{filename}: no text found. It may be a scanned PDF (OCR needed).")
        continue

    (settings.upload_dir / filename).write_bytes(pdf_bytes)
    chars = sum(len(p.text) for p in pages)
    st.success(f"{filename}: {len(pages)} pages with text, {chars:,} characters")

    with st.expander(f"Preview {filename}"):
        available = [p.page for p in pages]
        chosen = st.selectbox("Page", available, key=f"page_{filename}")
        st.text(next(p.text for p in pages if p.page == chosen))
