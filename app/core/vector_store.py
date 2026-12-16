"""Single-process persistent library with content-addressed uploads."""
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import Settings
from app.core.chunker import split
from app.core.embedder import Embedder
from app.core.loaders import extract
from app.schemas import Document

log = logging.getLogger(__name__)


class Library:
    """Serialize indexing and reads so queries never see an in-progress upload."""

    def __init__(self, cfg: Settings, encoder: Embedder) -> None:
        self.cfg, self.encoder = cfg, encoder
        self.lock = RLock()
        self.uploads = cfg.data_dir / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(cfg.data_dir / "chroma"), settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            "notes", embedding_function=None,
            metadata={"hnsw:space": "cosine", "encoder": cfg.embed_model})
        if self.collection.metadata.get("encoder") != cfg.embed_model:
            raise RuntimeError("Use a new DATA_DIR when changing EMBED_MODEL")

    def documents(self) -> list[Document]:
        """Read just the first chunk metadata of each document."""
        with self.lock:
            rows = self.collection.get(where={"chunk_index": 0}, include=["metadatas"])
            return sorted((Document(**m) for m in rows["metadatas"]),
                          key=lambda d: d.uploaded_at, reverse=True)

    def add(self, name: str, raw: bytes, subject: str) -> Document:
        """Deduplicate by bytes and roll back failed batches."""
        key = hashlib.sha256(raw).hexdigest()
        with self.lock:
            found = self.collection.get(ids=[key + ":0"], include=["metadatas"])
            if found["ids"]:
                return Document(**found["metadatas"][0])
            chunks = [(page, chunk) for page, body in extract(name, raw)
                      for chunk in split(body, self.cfg.chunk_size, self.cfg.chunk_overlap)]
            doc = Document(doc_id=key, filename=name, subject=subject, chunks=len(chunks),
                           uploaded_at=datetime.now(timezone.utc).isoformat())
            path = self.uploads / key
            batch = self.cfg.batch_size
            try:
                path.write_bytes(raw)
                for start in range(0, len(chunks), batch):
                    group = chunks[start:start + batch]
                    texts = [t for _, t in group]
                    self.collection.add(
                        ids=[f"{key}:{start+i}" for i in range(len(group))],
                        documents=texts, embeddings=self.encoder.encode(texts),
                        metadatas=[dict(doc.model_dump(), page=p, chunk_index=start+i)
                                   for i, (p, _) in enumerate(group)])
            except Exception:
                self.collection.delete(where={"doc_id": key})
                path.unlink(missing_ok=True)
                raise
            log.info("Indexed %s chunks for %s", len(chunks), key)
            return doc

    def delete(self, key: str) -> bool:
        """Remove all evidence and the original upload."""
        with self.lock:
            if not self.collection.get(ids=[key + ":0"], include=[])["ids"]:
                return False
            self.collection.delete(where={"doc_id": key})
            (self.uploads / key).unlink(missing_ok=True)
            return True
