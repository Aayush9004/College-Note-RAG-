"""JSON contracts shared by routes and the pipeline."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import settings


class Message(BaseModel):
    """A recent chat turn."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class Query(BaseModel):
    """Question and optional retrieval constraints."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(settings.top_k, ge=1, le=50)
    subject: str | None = Field(None, min_length=1, max_length=100)
    doc_id: str | None = Field(None, pattern="^[0-9a-f]{64}$")
    history: list[Message] = Field(default_factory=list, max_length=8)
    mmr: bool = False


class Document(BaseModel):
    """Indexed file summary."""

    doc_id: str
    filename: str
    subject: str
    uploaded_at: str
    chunks: int


class Source(BaseModel):
    """One numbered evidence passage."""

    doc_id: str
    filename: str
    page: int
    chunk_index: int
    snippet: str
    score: float


class Answer(BaseModel):
    """Grounded answer and ordered citations."""

    answer: str
    sources: list[Source]
