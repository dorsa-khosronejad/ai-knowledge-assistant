"""Small HTTP client the Streamlit UI uses to talk to the FastAPI backend."""
from typing import Any, Dict, List, Optional

import requests

from app.config import settings


class APIError(Exception):
    """Raised with a user-friendly message when the API call fails."""


class APIClient:
    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None, timeout: int = 120):
        self.base_url = (base_url or settings.api_url).rstrip("/")
        self.token = settings.api_token if token is None else token
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"X-API-Key": self.token} if self.token else {}
        try:
            response = requests.request(
                method, f"{self.base_url}{path}", headers=headers, timeout=self.timeout, **kwargs
            )
        except requests.ConnectionError:
            raise APIError(
                f"Cannot reach the API at {self.base_url}. "
                "Start it with: uvicorn app.api:app --port 8000"
            )
        except requests.Timeout:
            raise APIError("The API took too long to respond. Try again.")

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str):
                detail = f"Request failed (HTTP {response.status_code})."
            raise APIError(detail)
        return response.json()

    def health(self) -> Dict[str, str]:
        return self._request("GET", "/health")

    def documents(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/documents")

    def upload(self, filename: str, data: bytes) -> Dict[str, Any]:
        files = {"file": (filename, data, "application/pdf")}
        return self._request("POST", "/documents", files=files)

    def delete(self, doc_id: str) -> None:
        self._request("DELETE", f"/documents/{doc_id}")

    def ask(self, question: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
        return self._request("POST", "/ask", json={"question": question, "history": history})

    def feedback(self, query_id: int, rating: int) -> None:
        self._request("POST", "/feedback", json={"query_id": query_id, "rating": rating})

    def stats(self) -> Dict[str, Any]:
        return self._request("GET", "/stats")
