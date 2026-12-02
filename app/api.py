import logging
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.logging_config import setup_logging
from app.services import rag, usage, vector_store
from app.services.embeddings import EmbeddingError
from app.services.ingestion import index_pdf
from app.services.pdf_extractor import PDFExtractionError
from app.services.rag import RAGError

setup_logging()
logger = logging.getLogger(__name__)

EXCERPT_CHARS = 500


def require_token(x_api_key: Optional[str] = Header(default=None)) -> None:
    """If API_TOKEN is set, every request (except /health) must send it as X-API-Key."""
    expected = settings.api_token
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ---------- Schemas ----------
class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=settings.max_question_chars)
    history: List[HistoryMessage] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


class SourceOut(BaseModel):
    number: int
    document: str
    page: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    query_id: int
    answer: str
    found: bool
    sources: List[SourceOut]
    latency_ms: int


class FeedbackRequest(BaseModel):
    query_id: int
    rating: Literal[-1, 1]
    comment: Optional[str] = Field(default=None, max_length=1000)


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    already_indexed: bool


class DocumentOut(BaseModel):
    doc_id: str
    document: str
    chunks: int


# ---------- App ----------
app = FastAPI(title="AI Knowledge Assistant API", version="1.0.0")
router = APIRouter(dependencies=[Depends(require_token)])


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.post("/documents", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    filename = Path(file.filename or "").name  # strip any path components
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File is larger than the {settings.max_upload_mb} MB limit."
        )

    try:
        result = index_pdf(data, filename)
    except PDFExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    if not result.already_indexed:
        if result.chunks == 0:
            raise HTTPException(
                status_code=422,
                detail=f"No text found in '{filename}'. It may be a scanned PDF (OCR is not supported).",
            )
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        (settings.upload_dir / filename).write_bytes(data)

    return UploadResponse(
        doc_id=result.doc_id,
        filename=filename,
        pages=result.pages,
        chunks=result.chunks,
        already_indexed=result.already_indexed,
    )


@router.get("/documents", response_model=List[DocumentOut])
def list_documents() -> List[DocumentOut]:
    return [
        DocumentOut(doc_id=doc_id, document=info["document"], chunks=info["chunks"])
        for doc_id, info in vector_store.list_documents().items()
    ]


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, str]:
    if not vector_store.is_indexed(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    vector_store.delete_document(doc_id)
    return {"status": "deleted"}


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    started = time.perf_counter()
    history = [m.model_dump() for m in request.history]
    try:
        answer = rag.answer_question(request.question, history)
    except (EmbeddingError, RAGError) as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    latency_ms = int((time.perf_counter() - started) * 1000)

    sources = [
        SourceOut(
            number=s.number,
            document=s.document,
            page=s.page,
            score=round(s.score, 4),
            excerpt=s.text[:EXCERPT_CHARS],
        )
        for s in answer.sources
    ]
    query_id = usage.log_query(
        question=request.question,
        answer=answer.text,
        found=answer.found,
        top_score=answer.top_score,
        latency_ms=latency_ms,
        sources=[{"document": s.document, "page": s.page, "score": s.score} for s in sources],
    )
    return AskResponse(
        query_id=query_id,
        answer=answer.text,
        found=answer.found,
        sources=sources,
        latency_ms=latency_ms,
    )


@router.post("/feedback")
def feedback(request: FeedbackRequest) -> Dict[str, str]:
    if not usage.set_feedback(request.query_id, request.rating, request.comment):
        raise HTTPException(status_code=404, detail="Unknown query id.")
    return {"status": "saved"}


@router.get("/stats")
def stats() -> Dict[str, Any]:
    return usage.stats()


app.include_router(router)
