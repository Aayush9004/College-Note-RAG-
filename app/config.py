"""Read environment overrides once at startup."""
import os
from typing import Literal
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class Settings(BaseModel):
    """Validated runtime settings."""

    llm_provider: Literal["gemini", "claude", "groq"] = "claude"
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.8-flash"
    anthropic_api_key: SecretStr = SecretStr("")
    claude_model: str = "claude-haiku-5-5"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: Path = ROOT / "data"
    chunk_size: int = Field(800, gt=0)
    chunk_overlap: int = Field(150, ge=0)
    top_k: int = Field(5, ge=1, le=50)
    batch_size: int = Field(32, ge=1, le=512)
    max_upload_mb: int = Field(20, gt=0)

    @model_validator(mode="after")
    def check_overlap(self) -> "Settings":
        """Ensure each window advances."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


settings = Settings(**{k: os.environ[k.upper()] for k in Settings.model_fields
                       if k.upper() in os.environ})

