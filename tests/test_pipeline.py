"""End-to-end ingestion and retrieval over the sample PDFs, using fake embeddings."""
from app.services import vector_store
from app.services.ingestion import index_pdf


def index_all(sample_pdfs):
    return {name: index_pdf(path.read_bytes(), name) for name, path in sample_pdfs.items()}


def test_all_sample_documents_are_indexed_with_page_numbers(store, sample_pdfs):
    results = index_all(sample_pdfs)
    assert results["Travel_and_Expense_Policy.pdf"].pages == 4
    assert results["Remote_Work_Guidelines.pdf"].pages == 3
    assert len(vector_store.list_documents()) == 3


def test_retrieval_returns_the_right_document_and_page(store, sample_pdfs):
    index_all(sample_pdfs)
    cases = [
        ("hotel limit per night in major cities", "Travel_and_Expense_Policy.pdf", 2),
        ("how many characters long must passwords be", "Information_Security_Policy.pdf", 2),
        ("home office allowance", "Remote_Work_Guidelines.pdf", 2),
        ("working abroad days per calendar year", "Remote_Work_Guidelines.pdf", 3),
    ]
    for question, document, page in cases:
        top = vector_store.search(question, 3)[0]
        assert (top.document, top.page) == (document, page), question


def test_indexing_the_same_file_twice_creates_no_duplicates(store, sample_pdfs):
    path = sample_pdfs["Remote_Work_Guidelines.pdf"]
    first = index_pdf(path.read_bytes(), path.name)
    count = store.count()
    second = index_pdf(path.read_bytes(), path.name)
    assert first.already_indexed is False
    assert second.already_indexed is True
    assert store.count() == count


def test_deleting_a_document_removes_its_chunks(store, sample_pdfs):
    results = index_all(sample_pdfs)
    vector_store.delete_document(results["Remote_Work_Guidelines.pdf"].doc_id)
    names = {d["document"] for d in vector_store.list_documents().values()}
    assert "Remote_Work_Guidelines.pdf" not in names
    assert all(r.document != "Remote_Work_Guidelines.pdf" for r in vector_store.search("remote work", 10))
