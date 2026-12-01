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

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"


settings = Settings()
