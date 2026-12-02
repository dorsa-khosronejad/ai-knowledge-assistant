import pandas as pd
import streamlit as st

from app.config import settings
from app.logging_config import setup_logging
from app.ui_client import APIClient, APIError

setup_logging()
st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚", layout="wide")
client = APIClient()

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------- Helpers ----------
def render_sources(sources, show_scores):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            score = f"  ·  similarity {s['score']:.2f}" if show_scores else ""
            st.markdown(f"**[{s['number']}] {s['document']}, page {s['page']}**{score}")
            st.caption(s["excerpt"])


def send_feedback(message, rating):
    try:
        client.feedback(message["query_id"], rating)
    except APIError as exc:
        st.error(str(exc))
        return
    message["rating"] = rating
    st.rerun()


def render_feedback(idx, message):
    if message.get("rating"):
        st.caption("Thanks for the feedback 🙏")
        return
    up, down, _ = st.columns([1, 1, 10])
    if up.button("👍", key=f"up_{idx}", help="Helpful"):
        send_feedback(message, 1)
    if down.button("👎", key=f"down_{idx}", help="Not helpful"):
        send_feedback(message, -1)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("📚 Knowledge Assistant")
    page = st.radio("View", ["Chat", "Usage"], horizontal=True)

    st.divider()
    st.subheader("Documents")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if uploaded_files and st.button("Index documents", type="primary"):
        for uploaded in uploaded_files:
            try:
                with st.spinner(f"Indexing {uploaded.name}..."):
                    result = client.upload(uploaded.name, uploaded.getvalue())
            except APIError as exc:
                st.error(f"{uploaded.name}: {exc}")
                continue
            if result["already_indexed"]:
                st.info(f"{result['filename']}: already indexed.")
            else:
                st.success(f"{result['filename']}: {result['pages']} pages, {result['chunks']} chunks")

    st.divider()
    st.subheader("Indexed documents")
    try:
        documents = client.documents()
    except APIError as exc:
        documents = []
        st.error(str(exc))

    if not documents:
        st.caption("Nothing indexed yet.")
    for doc in documents:
        col1, col2 = st.columns([4, 1])
        col1.write(f"{doc['document']}  \n:gray[{doc['chunks']} chunks]")
        if col2.button("🗑", key=f"del_{doc['doc_id']}", help="Remove from index"):
            try:
                client.delete(doc["doc_id"])
            except APIError as exc:
                st.error(str(exc))
            else:
                st.rerun()

    st.divider()
    show_scores = st.checkbox("Show similarity scores", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------- Chat page ----------
def chat_page():
    st.title("📚 AI Knowledge Assistant")
    st.caption("Ask questions about your PDFs. Answers come only from the documents, with page citations.")

    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("sources"):
                    render_sources(message["sources"], show_scores)
                if message.get("query_id"):
                    render_feedback(idx, message)

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-settings.max_history_messages :]
    ]
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = client.ask(question, history)
        except APIError as exc:
            st.error(str(exc))
            return

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "query_id": result["query_id"],
        }
    )
    st.rerun()


# ---------- Usage page ----------
def usage_page():
    st.title("📊 Usage")
    try:
        stats = client.stats()
    except APIError as exc:
        st.error(str(exc))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions asked", stats["total_queries"])
    c2.metric("Refused (not in documents)", f"{stats['refusal_rate']:.0%}")
    c3.metric("Avg. response time", f"{stats['avg_latency_ms'] / 1000:.1f} s")
    satisfaction = stats["satisfaction"]
    c4.metric("Helpful votes", f"{satisfaction:.0%}" if satisfaction is not None else "–")

    st.subheader("Questions per day (last 14 days)")
    st.bar_chart(pd.DataFrame(stats["per_day"]).set_index("day"))

    st.subheader("Recent answers rated 👎")
    st.caption("Start here when deciding what to improve next.")
    if not stats["downvoted"]:
        st.write("None yet.")
    for item in stats["downvoted"]:
        with st.expander(item["question"]):
            st.write(item["answer"])
            st.caption(item["created_at"])


if page == "Chat":
    chat_page()
else:
    usage_page()
