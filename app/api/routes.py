"""HTTP endpoints for the local study library."""
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Path as Param, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.core.llm import ProviderError
from app.core.rag_pipeline import prepare
from app.schemas import Answer, Document, Query

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    """Report local index availability without calling Claude."""
    request.app.state.library.collection.count()
    return {"status": "ok"}


@router.get("/documents")
def documents(request: Request) -> list[Document]:
    """List indexed files."""
    return request.app.state.library.documents()


@router.post("/documents/upload")
def upload(request: Request, file: UploadFile,
           subject: Annotated[str, Form(max_length=100)] = "") -> Document:
    """Accept one multipart upload, returning the existing record for duplicates."""
    lib = request.app.state.library
    limit = lib.cfg.max_upload_mb * 1024**2
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"Maximum size is {lib.cfg.max_upload_mb} MB.")
    if not raw:
        raise HTTPException(400, "The file is empty.")
    name = Path((file.filename or "").replace("\\", "/")).name
    try:
        return lib.add(name, raw, subject.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/documents/{doc_id}", status_code=204)
def delete(request: Request, doc_id: Annotated[str, Param(pattern="^[0-9a-f]{64}$")]) -> None:
    """Delete one indexed file."""
    if not request.app.state.library.delete(doc_id):
        raise HTTPException(404, "Document not found.")


@router.post("/query")
def query(request: Request, body: Query) -> Answer:
    """Collect all answer deltas into a single response."""
    state = request.app.state
    sources, tokens = prepare(state.library, state.provider, body)
    return Answer(answer="".join(tokens), sources=sources)


@router.post("/query/stream")
def stream(request: Request, body: Query) -> StreamingResponse:
    """Emit JSON payloads with named SSE events."""
    state = request.app.state
    sources, tokens = prepare(state.library, state.provider, body)

    def events() -> Iterator[str]:
        """Surface mid-stream failures after HTTP headers have been sent."""
        yield "event: sources\ndata: " + json.dumps([s.model_dump() for s in sources]) + "\n\n"
        try:
            for token in tokens:
                yield "event: token\ndata: " + json.dumps(token) + "\n\n"
            yield "event: done\ndata: {}\n\n"
        except ProviderError as exc:
            logging.getLogger(__name__).warning("Generation interrupted")
            yield "event: error\ndata: " + json.dumps(str(exc)) + "\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
