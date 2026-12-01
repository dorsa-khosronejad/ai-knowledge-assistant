from pathlib import Path

import streamlit as st

from app.config import settings
from app.logging_config import setup_logging
from app.services import vector_store
from app.services.embeddings import EmbeddingError
from app.services.ingestion import index_pdf
from app.services.pdf_extractor import PDFExtractionError

setup_logging()
settings.upload_dir.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 AI Knowledge Assistant")

# ---------- Sidebar: upload + library ----------
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True
    )

    if uploaded_files and st.button("Index documents", type="primary"):
        for uploaded in uploaded_files:
            filename = Path(uploaded.name).name
            size_mb = uploaded.size / (1024 * 1024)
            if size_mb > settings.max_upload_mb:
                st.error(f"{filename}: exceeds {settings.max_upload_mb} MB limit.")
                continue

            pdf_bytes = uploaded.getvalue()
            try:
                with st.spinner(f"Indexing {filename}..."):
                    result = index_pdf(pdf_bytes, filename)
            except (PDFExtractionError, EmbeddingError) as exc:
                st.error(str(exc))
                continue

            if result.already_indexed:
                st.info(f"{filename}: already indexed.")
            elif result.chunks == 0:
                st.warning(f"{filename}: no text found (scanned PDF? OCR needed).")
            else:
                (settings.upload_dir / filename).write_bytes(pdf_bytes)
                st.success(f"{filename}: {result.pages} pages, {result.chunks} chunks")

    st.divider()
    st.subheader("Indexed documents")
    docs = vector_store.list_documents()
    if not docs:
        st.caption("Nothing indexed yet.")
    for doc_id, info in docs.items():
        col1, col2 = st.columns([4, 1])
        col1.write(f"{info['document']}  \n:gray[{info['chunks']} chunks]")
        if col2.button("🗑", key=f"del_{doc_id}", help="Remove from index"):
            vector_store.delete_document(doc_id)
            st.rerun()

# ---------- Main: retrieval test ----------
st.subheader("Test retrieval")
st.caption("Day 2 check: do the right passages come back? (LLM answers come on Day 3.)")

question = st.text_input("Ask something about your documents")

if question:
    try:
        with st.spinner("Searching..."):
            results = vector_store.search(question, settings.top_k)
    except EmbeddingError as exc:
        st.error(str(exc))
        results = []

    if not results:
        st.info("No results. Index a document first.")
    for r in results:
        st.markdown(f"**{r.document}, page {r.page}**  ·  similarity `{r.score:.2f}`")
        st.text(r.text)
        st.divider()
