from app.services import rag
from app.services.vector_store import RetrievedChunk


def test_low_scores_return_not_found_without_calling_llm(monkeypatch):
    weak = [RetrievedChunk("a.pdf", 1, "unrelated text", 0.05)]
    monkeypatch.setattr(rag.vector_store, "search", lambda q, k: weak)

    def fail(*args, **kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(rag, "OpenAI", fail)

    answer = rag.answer_question("anything")
    assert answer.found is False
    assert answer.text == rag.NOT_FOUND
    assert answer.sources == []


def test_no_documents_returns_not_found(monkeypatch):
    monkeypatch.setattr(rag.vector_store, "search", lambda q, k: [])
    assert rag.answer_question("anything").found is False


def test_context_is_numbered_with_document_and_page():
    chunks = [
        RetrievedChunk("a.pdf", 3, "First passage", 0.5),
        RetrievedChunk("b.pdf", 9, "Second passage", 0.4),
    ]
    context = rag.build_context(chunks)
    assert "[1] (a.pdf, page 3)" in context
    assert "[2] (b.pdf, page 9)" in context
