import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.15"))
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
    max_history_messages: int = int(os.getenv("MAX_HISTORY_MESSAGES", "6"))
    api_url: str = os.getenv("API_URL", "http://localhost:8000")
    api_token: str = os.getenv("API_TOKEN", "")

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def usage_db_path(self) -> Path:
        return self.data_dir / "usage.db"


settings = Settings()
