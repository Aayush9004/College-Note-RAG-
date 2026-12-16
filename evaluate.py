"""Exercise real retrieval in an isolated library with optional offline answers."""
import argparse
from collections.abc import Iterator

from fastapi.testclient import TestClient

from app.config import ROOT, settings
from app.main import create_app


class Extractive:
    """Show the top passage when testing without Claude."""

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Quote the first retrieved passage verbatim."""
        yield prompt.split("[1] ", 1)[1].split("\n\n", 1)[0] + " [1]"


def main() -> None:
    """Run sample questions and print ranked evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="quote top passage instead of calling Claude")
    args = parser.parse_args()
    cfg = settings.model_copy(update={"data_dir": settings.data_dir / "evaluation"})
    with TestClient(create_app(cfg, Extractive() if args.offline else None)) as c:
        path = ROOT / "samples/biology.md"
        upload = c.post("/documents/upload", files={"file": (path.name, path.read_bytes())})
        upload.raise_for_status()
        for question in ("Where does photosynthesis happen?", "How do cells generate ATP?",
                         "What is a gene?"):
            result = c.post("/query", json={"question": question, "top_k": 2,
                                            "doc_id": upload.json()["doc_id"]})
            if not result.is_success:
                raise SystemExit(result.text)
            print("\n", question, "\n", result.json()["answer"])
            for i, src in enumerate(result.json()["sources"], 1):
                print(f"[{i}] {src['filename']} section {src['page']} ({src['score']:.3f})")


if __name__ == "__main__":
    main()
