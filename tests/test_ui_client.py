import pytest
import requests

from app import ui_client
from app.ui_client import APIClient, APIError


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_success_returns_json_and_sends_token(monkeypatch):
    seen = {}

    def fake_request(method, url, headers, timeout, **kwargs):
        seen.update(method=method, url=url, headers=headers)
        return FakeResponse(200, [{"doc_id": "1"}])

    monkeypatch.setattr(ui_client.requests, "request", fake_request)
    client = APIClient(base_url="http://api:8000/", token="abc")
    assert client.documents() == [{"doc_id": "1"}]
    assert seen["url"] == "http://api:8000/documents"
    assert seen["headers"] == {"X-API-Key": "abc"}


def test_api_error_detail_is_surfaced(monkeypatch):
    monkeypatch.setattr(
        ui_client.requests, "request",
        lambda *a, **k: FakeResponse(422, {"detail": "'x.pdf' is not a valid PDF."}),
    )
    with pytest.raises(APIError, match="not a valid PDF"):
        APIClient(base_url="http://api", token="").upload("x.pdf", b"nope")


def test_validation_errors_get_a_generic_message(monkeypatch):
    monkeypatch.setattr(
        ui_client.requests, "request",
        lambda *a, **k: FakeResponse(422, {"detail": [{"loc": ["body"], "msg": "bad"}]}),
    )
    with pytest.raises(APIError, match="HTTP 422"):
        APIClient(base_url="http://api", token="").ask("hi", [])


def test_connection_error_explains_how_to_start_the_api(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(ui_client.requests, "request", boom)
    with pytest.raises(APIError, match="uvicorn app.api:app"):
        APIClient(base_url="http://api", token="").health()


def test_timeout_has_a_friendly_message(monkeypatch):
    def slow(*args, **kwargs):
        raise requests.ReadTimeout("slow")

    monkeypatch.setattr(ui_client.requests, "request", slow)
    with pytest.raises(APIError, match="too long"):
        APIClient(base_url="http://api", token="").stats()
