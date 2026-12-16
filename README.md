# College Notes RAG Assistant

Ask questions across your course notes and expand each numbered source to inspect the evidence. FastAPI serves both the API and a plain JavaScript interface. This is a single-user local app. Anyone with access to the server can read and delete notes or consume API credits. Keep it on localhost.

## Quick start

Use Python 3.11 or newer. From the project directory in PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux use `python3 -m venv .venv`, `source .venv/bin/activate`, then the same pip command and `cp .env.example .env`. Set `GROQ_API_KEY` in the new file. The example uses `LLM_PROVIDER=groq` and `GROQ_MODEL=openai/gpt-oss-20b`. On Windows you can double-click `Start Assistant.cmd` after setup. To switch to Gemini set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`. You can change `GEMINI_MODEL` as needed. To use Claude instead, set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY`. Choose a [Claude model](https://platform.claude.com/docs/en/about-claude/models/overview) available to your account with `CLAUDE_MODEL`. Restart after changing settings.

```sh
uvicorn app.main:app --reload
```

Open [the assistant](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). Upload `samples/biology.md`, enter Biology as the subject and ask “Where does photosynthesis happen?” Expand [1] to check the passage. Then ask “What does it release?” The first upload downloads MiniLM from Hugging Face unless it is already cached. Allow time for PyTorch installation and model download.

## Architecture

```mermaid
flowchart TD
    UI[Browser or API client] --> API[FastAPI]
    API --> H[SHA-256 deduplication]
    H --> F[Local uploads]
    H --> P[Page and section extraction]
    P --> C[Overlapping chunks]
    C --> E[Local MiniLM]
    E --> V[(Persistent Chroma)]
    API --> Q[Question]
    Q -->|with history| W[LLM standalone rewrite]
    W --> R[MiniLM query and filtered cosine search]
    Q -->|no history| R
    V --> R
    R --> M[Optional MMR]
    M --> L[LLM with numbered context]
    L --> A[JSON answer or SSE with sources]
    A --> UI
```

## How retrieval works

- The SHA-256 hash of the original bytes is the document ID. Re-uploading identical bytes returns the original filename, subject and timestamp. Delete first to change these.
- PyMuPDF reads physical pages and strips repeated edge lines where possible. Word headings, Markdown headings and text form feeds delimit logical sections. Source `page` is one-based and refers to a section for non-PDFs. Plain text must be UTF-8. Image-only scans need OCR before upload.
- Within each section, the splitter prefers newlines, sentence endings and spaces before cutting at a character limit. Each chunk stores its zero-based index and document metadata. Normalized embeddings run locally on CPU. The index and original files live under `DATA_DIR/chroma` and `DATA_DIR/uploads`.
- Search returns cosine similarity (higher is closer, not a confidence probability). Optional MMR considers up to four times the requested count and weights relevance at 70% and diversity at 30%. Combined filters require both an exact subject match and the document ID.
- The browser sends up to six recent messages for question rewriting. The API accepts up to eight. The selected provider receives that history for rewriting, then the standalone question and retrieved excerpts for answering. Only upload material you can share with the provider. Provider calls may incur charges. The app does not store chat history on the server.
- The answer prompt requests numbered citations and “I couldn't find this in your notes” for insufficient evidence. Empty searches return that message locally. Check citations yourself because model grounding is not guaranteed.

## Configuration

See `.env.example` for defaults. `CHUNK_SIZE` is 800 characters, `CHUNK_OVERLAP` is 150, `BATCH_SIZE` is 32, `TOP_K` is 5 (allowed 1–50) and `MAX_UPLOAD_MB` is 20 per file. Keep overlap below size. After changing `EMBED_MODEL`, use a fresh `DATA_DIR` and re-upload. Chunking changes only affect new uploads. Run one worker because library locking is process-local.

For OpenAI or Ollama implement `Provider.stream(system, prompt)` in `app/core/llm.py`. Yield text strings and translate upstream failures to `ProviderError`. Pass your instance to `create_app(provider=...)` in `app/main.py`. Both generation and rewriting share this interface.

## API examples

These examples use Bash. On Windows use curl.exe with suitable shell quoting. Copy the returned doc_id into DOC_ID before deleting.

```bash
BASE=http://127.0.0.1:8000
curl "$BASE/health"
curl -F 'file=@samples/biology.md' -F 'subject=Biology' "$BASE/documents/upload"
curl "$BASE/documents"
curl -H 'Content-Type: application/json' -d '{"question":"What is a gene?","subject":"Biology","top_k":2,"mmr":true}' "$BASE/query"
curl -N -H 'Content-Type: application/json' -d '{"question":"What does it release?","history":[{"role":"user","content":"Explain photosynthesis"}]}' "$BASE/query/stream"
DOC_ID=replace_with_returned_hash
curl -i -X DELETE "$BASE/documents/$DOC_ID"
```

Both query routes accept optional `doc_id`, `subject`, `top_k`, `mmr` and `history`. JSON replies contain `answer` and ordered `sources` with filename, page, snippet, score, document ID and chunk index. SSE sends a `sources` array, JSON string `token` events and a `done` event. Handle `error` instead of `done` if generation fails mid-stream. The browser uses the JSON route. HTTP 400 indicates unreadable input, 413 an oversized upload, 422 invalid fields and 502 an upstream generation failure before a response starts. Health checks local storage only.

## Tests and evaluation

```sh
python -m pytest -q
python evaluate.py --offline
python evaluate.py
```

Tests use temporary Chroma databases, deterministic vectors and mocked generation. The offline demo uses real MiniLM and quotes the top passage without calling the provider. Cache MiniLM first and set `HF_HUB_OFFLINE=1` to prevent network checks. The default demo calls the configured provider. Both print answers and ranked sources for three questions in a separate `DATA_DIR/evaluation` index.

## Docker

```sh
docker build -t college-notes-rag .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -v college-notes:/srv/data -v college-models:/root/.cache/huggingface college-notes-rag
```

Keep `DATA_DIR=./data` for these volume mounts. The image excludes local secrets and notes.

## Future improvements

Combine keyword and vector retrieval for exact formulas and course codes, add OCR for scanned notes, and introduce authentication with per-user storage and authorization before shared deployment.
