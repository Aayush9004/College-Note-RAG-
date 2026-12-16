"""Application factory and production entry point."""
import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import ROOT, Settings, settings
from app.core.embedder import Embedder
from app.core.llm import Claude, Gemini, Groq, Provider, ProviderError
from app.core.vector_store import Library

logging.basicConfig(level=logging.INFO)


def create_app(cfg: Settings = settings, provider: Provider | None = None,
               encoder: Embedder | None = None) -> FastAPI:
    """Allow tests and alternate providers to supply dependencies."""
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Open the persistent database when the server starts."""
        application.state.library = Library(cfg, encoder or Embedder(cfg.embed_model))
        providers = {"groq": Groq, "gemini": Gemini, "claude": Claude}
        application.state.provider = provider or providers[cfg.llm_provider](cfg)
        yield

    api = FastAPI(title="College Notes RAG Assistant", lifespan=lifespan)

    @api.exception_handler(ProviderError)
    async def unavailable(_: Request, exc: ProviderError) -> JSONResponse:
        """Map upstream failures to a gateway error."""
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @api.exception_handler(Exception)
    async def internal(_: Request, exc: Exception) -> JSONResponse:
        """Log diagnostic details only on the server."""
        logging.getLogger(__name__).exception("Request failed", exc_info=exc)
        return JSONResponse({"detail": "Processing failed. Check server logs."}, status_code=500)

    api.include_router(router)
    api.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="frontend")
    return api


app = create_app()

