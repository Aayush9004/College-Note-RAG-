"""Offline tests using real persistent Chroma and deterministic model doubles."""
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.chunker import split
from app.core.embedder import Embedder
from app.core.llm import ProviderError
from app.core.rag_pipeline import MISSING
from app.main import create_app


class Encoder(Embedder):
    """Two orthogonal topics make expected cosine scores exact."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Map biology and other text to distinct unit vectors."""
        return [[1., 0.] if "plant" in t.lower() else [0., 1.] for t in texts]


class Fake:
    """Track prompts and simulate both stages of generation."""

    def __init__(self) -> None:
        self.calls = []
        self.fail = False

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Return a standalone question or a two-part answer."""
        self.calls.append(prompt)
        if self.fail:
            raise ProviderError("offline")
        if system.startswith("Rewrite"):
            yield "What do plants need?"
        else:
            yield "Light"
            yield " [1]"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Keep each test library isolated."""
    cfg = Settings(data_dir=tmp_path, max_upload_mb=1, batch_size=1)
    with TestClient(create_app(cfg, Fake(), Encoder("fake"))) as c:
        yield c


def test_chunking() -> None:
    """Ensure overlap, boundary preference, and progress."""
    assert list(split("abcdefghij", 6, 2)) == ["abcdef", "efghij"]
    assert list(split("First sentence. Other words.", 20, 0))[0] == "First sentence."
    assert list(split("  ")) == []
    with pytest.raises(ValueError):
        list(split("text", 5, 5))


def seed(c: TestClient) -> str:
    """Add two logical sections."""
    result = c.post("/documents/upload", data={"subject": "Science"},
                    files={"file": ("a.md", b"# Math\nNumbers\n# Plants\nLight")})
    assert result.status_code == 200, result.text
    assert result.json()["chunks"] == 2
    return result.json()["doc_id"]


def test_lifecycle(client: TestClient) -> None:
    """Check deduplication, listing and complete removal."""
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    key = seed(client)
    assert seed(client) == key
    assert len(client.get("/documents").json()) == 1
    assert client.delete("/documents/" + key).status_code == 204
    assert client.delete("/documents/" + key).status_code == 404
    assert client.app.state.library.collection.count() == 0
    assert not (client.app.state.library.uploads / key).exists()


def test_retrieval(client: TestClient) -> None:
    """Check MMR, cosine scores, metadata, filters and query rewriting."""
    key = seed(client)
    q = dict(question="What do they need?", doc_id=key, subject="Science", mmr=True,
             history=[{"role": "user", "content": "Tell me about plants"}])
    result = client.post("/query", json=q).json()
    assert result["answer"] == "Light [1]"
    assert [(s["page"], s["score"]) for s in result["sources"]] == [(2, 1), (1, 0)]
    assert "[1] # Plants" in client.app.state.provider.calls[-1]
    assert len(client.post("/query", json=dict(q, top_k=1)).json()["sources"]) == 1
    assert client.post("/query", json=dict(q, subject="Arts")).json() == {
        "answer": MISSING, "sources": []}


def test_stream_and_failure(client: TestClient) -> None:
    """Check event ordering and both kinds of upstream error."""
    seed(client)
    q = {"question": "plants"}
    stream = client.post("/query/stream", json=q)
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert [line for line in stream.text.splitlines() if line.startswith("event:")] == [
        "event: sources", "event: token", "event: token", "event: done"]
    client.app.state.provider.fail = True
    assert client.post("/query", json=q).status_code == 502
    assert "event: error" in client.post("/query/stream", json=q).text


def test_validation(client: TestClient) -> None:
    """Reject malformed files and invalid questions."""
    for name, data, status in [("a.txt", b"", 400), ("a.exe", b"x", 400),
                               ("a.pdf", b"broken", 400), ("a.txt", b" " * 1048577, 413)]:
        assert client.post("/documents/upload", files={"file": (name, data)}).status_code == status
    for body in [{"question": " "}, {"question": "why", "top_k": 0}]:
        assert client.post("/query", json=body).status_code == 422


def test_pdf(client: TestClient) -> None:
    """Preserve physical page numbers after blank pages."""
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Plants need light")
        raw = pdf.tobytes()
    assert client.post("/documents/upload", files={"file": ("p.pdf", raw)}).is_success
    assert client.post("/query", json={"question": "plants"}).json()["sources"][0]["page"] == 2


def test_docx(client: TestClient) -> None:
    """Read Word paragraphs using python-docx."""
    from io import BytesIO
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_heading("Plants")
    doc.add_paragraph("Plants need light")
    buf = BytesIO()
    doc.save(buf)
    assert client.post("/documents/upload", files={"file": ("a.docx", buf.getvalue())}).is_success
    assert "light" in client.post("/query", json={"question": "plants"}).text

def test_claude_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the HTTP streaming parser with a recorded-shape fixture."""
    from contextlib import contextmanager
    import httpx
    from app.core.llm import Claude

    @contextmanager
    def response(*args: object, **kwargs: object) -> Iterator[httpx.Response]:
        """Simulate a Claude Messages response."""
        yield httpx.Response(200, request=httpx.Request("POST", "https://example.org"),
            text='event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Light [1]"}}\n\ndata: {"type":"message_stop"}\n\n')

    monkeypatch.setattr(httpx, "stream", response)
    assert list(Claude(Settings(anthropic_api_key="test")).stream("sys", "q")) == ["Light [1]"]
    with pytest.raises(ProviderError):
        list(Claude(Settings()).stream("sys", "q"))


def test_gemini_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise Gemini SSE parsing without sending notes externally."""
    import httpx
    from contextlib import contextmanager
    from app.core.llm import Gemini

    @contextmanager
    def response(*args: object, **kwargs: object) -> Iterator[httpx.Response]:
        """Return a simulated Gemini stream."""
        assert kwargs["headers"] == {"x-goog-api-key": "test"}
        yield httpx.Response(200, request=httpx.Request("POST", "https://example.org"),
            text='data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"hidden"},{"text":"Light"}]}}]}\n\ndata: {"candidates":[{"content":{"parts":[{"text":" [1]"}]},"finishReason":"STOP"}]}\n\n')

    monkeypatch.setattr(httpx, "stream", response)
    assert list(Gemini(Settings(gemini_api_key="test")).stream("sys", "q")) == ["Light", " [1]"]


def test_blocked_gemini_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinguish a local network restriction from an API rejection."""
    import httpx
    from app.core.llm import Gemini

    def blocked(*args: object, **kwargs: object) -> None:
        """Simulate the Windows socket policy error."""
        raise httpx.ConnectError("[WinError 10013]")

    monkeypatch.setattr(httpx, "stream", blocked)
    with pytest.raises(ProviderError, match="10013"):
        list(Gemini(Settings(gemini_api_key="test")).stream("sys", "q"))


def test_groq_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check Groq selection and streamed output through both query endpoints."""
    import httpx
    from contextlib import contextmanager

    @contextmanager
    def response(method: str, url: str, **kwargs: object) -> Iterator[httpx.Response]:
        """Simulate reasoning and visible answer deltas."""
        assert kwargs["headers"]["Authorization"] == "Bearer test"
        assert kwargs["json"]["model"] == "openai/gpt-oss-20b"
        yield httpx.Response(200, request=httpx.Request(method, url),
            text='data: {"choices":[{"delta":{"reasoning":"hidden"}}]}\n\ndata: {"choices":[{"delta":{"content":"Light [1]"}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(httpx, "stream", response)
    cfg = Settings(data_dir=tmp_path, llm_provider="groq", groq_api_key="test")
    with TestClient(create_app(cfg, encoder=Encoder("fake"))) as c:
        seed(c)
        q = {"question": "plants"}
        assert c.post("/query", json=q).json()["answer"] == "Light [1]"
        assert 'data: "Light [1]"' in c.post("/query/stream", json=q).text
