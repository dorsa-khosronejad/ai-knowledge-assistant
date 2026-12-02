import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import api
from app.services import rag, usage, vector_store
from app.services.embeddings import EmbeddingError

EXPENSE = "Travel_and_Expense_Policy.pdf"


@pytest.fixture
def client(store, monkeypatch, tmp_path):
    cfg = dataclasses.replace(
        api.settings, data_dir=tmp_path, min_similarity=0.05, api_token="", max_upload_mb=25
    )
    for module in (api, usage, rag):
        monkeypatch.setattr(module, "settings", cfg)
    monkeypatch.setattr(rag, "_chat", lambda messages: "The policy states the limit [1].")
    return TestClient(api.app)


def upload(client, path):
    return client.post(
        "/documents", files={"file": (path.name, path.read_bytes(), "application/pdf")}
    )


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_full_flow(client, sample_pdfs):
    # upload (and idempotent re-upload)
    first = upload(client, sample_pdfs[EXPENSE])
    assert first.status_code == 200
    assert first.json()["pages"] == 4 and first.json()["already_indexed"] is False
    assert upload(client, sample_pdfs[EXPENSE]).json()["already_indexed"] is True

    # list
    docs = client.get("/documents").json()
    assert [d["document"] for d in docs] == [EXPENSE]

    # ask: answer comes back with a cited source (document + page)
    response = client.post("/ask", json={"question": "hotel limit per night in major cities"})
    body = response.json()
    assert response.status_code == 200 and body["found"] is True
    assert body["sources"][0]["document"] == EXPENSE and body["sources"][0]["page"] == 2

    # feedback and stats
    assert client.post("/feedback", json={"query_id": body["query_id"], "rating": 1}).status_code == 200
    stats = client.get("/stats").json()
    assert stats["total_queries"] == 1 and stats["thumbs_up"] == 1

    # delete, then the same question is refused
    assert client.delete(f"/documents/{docs[0]['doc_id']}").status_code == 200
    after = client.post("/ask", json={"question": "hotel limit per night"}).json()
    assert after["found"] is False and after["sources"] == []


def test_ask_without_documents_is_refused_and_logged(client, monkeypatch):
    monkeypatch.setattr(rag, "_chat", lambda messages: pytest.fail("LLM must not be called"))
    body = client.post("/ask", json={"question": "anything at all"}).json()
    assert body["found"] is False and body["answer"] == rag.NOT_FOUND
    assert client.get("/stats").json()["refused"] == 1


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
    too_long = "x" * 5000
    assert client.post("/ask", json={"question": too_long}).status_code == 422
    bad_role = {"question": "hi", "history": [{"role": "system", "content": "x"}]}
    assert client.post("/ask", json=bad_role).status_code == 422


def test_upload_rejects_bad_files(client, tmp_path):
    txt = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert txt.status_code == 415
    fake = client.post("/documents", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
    assert fake.status_code == 422 and "not a valid PDF" in fake.json()["detail"]


def test_upload_rejects_oversized_files(client, monkeypatch, sample_pdfs):
    small_limit = dataclasses.replace(api.settings, max_upload_mb=0)
    monkeypatch.setattr(api, "settings", small_limit)
    assert upload(client, sample_pdfs[EXPENSE]).status_code == 413


def test_path_traversal_in_filename_is_neutralised(client, sample_pdfs):
    data = sample_pdfs[EXPENSE].read_bytes()
    response = client.post(
        "/documents", files={"file": ("../../evil.pdf", data, "application/pdf")}
    )
    assert response.status_code == 200 and response.json()["filename"] == "evil.pdf"


def test_feedback_validation(client):
    assert client.post("/feedback", json={"query_id": 1, "rating": 5}).status_code == 422
    assert client.post("/feedback", json={"query_id": 999, "rating": 1}).status_code == 404


def test_delete_unknown_document_is_404(client):
    assert client.delete("/documents/doesnotexist").status_code == 404


def test_openai_failure_becomes_a_clean_502(client, sample_pdfs, monkeypatch):
    upload(client, sample_pdfs[EXPENSE])

    def broken(texts):
        raise EmbeddingError("OpenAI rate limit reached or no credit left.")

    monkeypatch.setattr(vector_store, "embed_texts", broken)
    response = client.post("/ask", json={"question": "hotel limit"})
    assert response.status_code == 502 and "credit" in response.json()["detail"]


def test_api_token_is_enforced_when_configured(client, monkeypatch):
    secured = dataclasses.replace(api.settings, api_token="s3cret")
    monkeypatch.setattr(api, "settings", secured)
    assert client.get("/health").status_code == 200  # health stays open
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200
