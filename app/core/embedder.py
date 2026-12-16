"""Load the local encoder only when needed."""
from functools import cached_property


class Embedder:
    """Produce normalized vectors for both documents and questions."""

    def __init__(self, name: str) -> None:
        self.name = name

    @cached_property
    def model(self) -> object:
        """Reuse the model for the lifetime of this process."""
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(self.name, device="cpu")

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch in input order."""
        return self.model.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()
