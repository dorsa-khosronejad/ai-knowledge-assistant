from pathlib import Path

import streamlit as st

from app.config import settings
from app.logging_config import setup_logging
from app.services import vector_store
from app.services.embeddings import EmbeddingError
from app.services.ingestion import index_pdf
from app.services.pdf_extractor import PDFExtractionError
from app.services.rag import RAGError, answer_question

setup_logging()
settings.upload_dir.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 AI Knowledge Assistant")
st.caption("Ask questions about your PDFs. Answers come only from the documents.")

# ---------- Sidebar ----------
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

    st.divider()
    show_scores = st.checkbox("Show similarity scores", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def render_sources(sources, show_scores):
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            score = f"  ·  similarity {s.score:.2f}" if show_scores else ""
            st.markdown(f"**[{i}] {s.document}, page {s.page}**{score}")
            st.text(s.text)


# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"], show_scores)

question = st.chat_input("Ask a question about your documents")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                answer = answer_question(question)
        except (EmbeddingError, RAGError) as exc:
            st.error(str(exc))
        else:
            st.markdown(answer.text)
            if answer.sources:
                render_sources(answer.sources, show_scores)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer.text, "sources": answer.sources}
            )
