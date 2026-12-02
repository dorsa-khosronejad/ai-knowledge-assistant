# AI Knowledge Assistant

Upload PDF documents, ask questions in plain language, and get an answer with the **document name and page number** it came from. If the documents don't contain the answer, the assistant says so instead of guessing.

Built as an internal-tool prototype: a team (Operations, Legal, Finance) can ask questions about policies, contracts or manuals and verify every answer against the source page.

![Chat with cited sources](docs/screenshot.png)

![Usage and feedback dashboard](docs/screenshot2.png)

## What it does

- Upload PDFs; text is extracted page by page so page numbers stay exact
- Hybrid-free, simple retrieval: chunk, embed (OpenAI), store in ChromaDB, search by cosine similarity
- Answers use **only** the retrieved passages and cite them as `[1]`, `[2]`
- Only the passages the answer actually cites are shown as sources
- Refuses with *"I couldn't find this in the documents."* when evidence is weak. In that case the LLM is never called
- Follow-up questions ("and for smaller cities?") are rewritten into standalone queries before searching
- Thumbs up/down on every answer, plus a usage page (questions per day, refusal rate, response time, satisfaction, answers rated down)
- REST API (FastAPI) with the Streamlit UI as a thin client of it

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP| API[FastAPI]
    API --> ING[Ingestion<br/>extract, chunk, embed]
    API --> RAG[RAG service]
    ING --> CH[(ChromaDB)]
    RAG --> CH
    RAG --> LLM[OpenAI chat model]
    ING --> EMB[OpenAI embeddings]
    RAG --> EMB
    API --> DB[(SQLite<br/>usage + feedback)]
```

Answer flow: question -> embed -> top-k chunks -> drop chunks below `MIN_SIMILARITY` -> nothing left? refuse (no LLM call) : send numbered passages + question to the LLM -> parse `[n]` citations -> return answer + cited sources.

## Quick start

Requires Python 3.9+ and an OpenAI API key with billing credit.

```bash
git clone <your-repo-url> && cd ai-knowledge-assistant
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then put your OPENAI_API_KEY in .env
./run_dev.sh                    # API on :8000, UI on :8501
```

Open http://localhost:8501 and upload the PDFs from `sample_docs/` (three fictional company policies) to try it. Try: *"What is the hotel limit in major cities?"*, *"Which systems need multi-factor authentication?"*, then something unanswerable like *"How do I bake sourdough?"*.

Without the script, run the two processes yourself:

```bash
python -m uvicorn app.api:app --port 8000
python -m streamlit run streamlit_app.py
```

### Docker

```bash
cp .env.example .env            # add your key
docker compose up --build       # UI on :8501, API on :8000
```

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness check (always open) |
| `POST /documents` | Upload and index a PDF (multipart `file`) |
| `GET /documents` | List indexed documents |
| `DELETE /documents/{doc_id}` | Remove a document from the index |
| `POST /ask` | `{question, history[]}` returns answer, cited sources, `query_id` |
| `POST /feedback` | `{query_id, rating: 1 or -1}` |
| `GET /stats` | Usage and satisfaction numbers |

Interactive docs at http://localhost:8000/docs. If `API_TOKEN` is set, send it as the `X-API-Key` header.

## Configuration

All settings are environment variables (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none | Required |
| `CHAT_MODEL` | `gpt-4o-mini` | Model that writes answers |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model that embeds chunks and questions |
| `TOP_K` | 5 | Passages retrieved per question |
| `MIN_SIMILARITY` | 0.15 | Below this cosine similarity a passage is ignored |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | Characters per chunk / shared between neighbours |
| `MAX_UPLOAD_MB` | 25 | Upload size limit |
| `API_TOKEN` | empty | Optional shared secret for the API |

## Evaluation

The "I couldn't find this" threshold is chosen from measured scores, not by feel.

```bash
python -m scripts.evaluate      # needs the API key, costs a few cents
```

It indexes the three sample PDFs into a separate index, asks 28 questions (21 answerable, 7 out of scope, including a page that contains a hidden prompt-injection instruction), and writes `docs/EVAL_RESULTS.md` with: retrieval hit rate, correct citations, correct refusals, injection resistance, and a **threshold sweep** showing how `MIN_SIMILARITY` trades answering good questions against blocking bad ones.

Results from my run: see [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md).

## Tests

```bash
pytest -q       # 54 tests, no API key needed: embeddings and the LLM are faked
ruff check .
```

The tests cover PDF extraction (including corrupt and password-protected files), chunking, citation parsing, the refusal rule, follow-up rewriting, every API endpoint and error path, usage tracking, the API client, and the evaluation scoring. CI runs lint and tests on every push (`.github/workflows/ci.yml`).

## Design decisions

- **Chunks never cross page boundaries.** Each chunk has exactly one page number, so a citation is always precise. The cost: a sentence that spans two pages is split.
- **1000 characters with 200 overlap.** Small enough to be specific, large enough to keep context. Overlap keeps a fact retrievable when it falls on a boundary.
- **Refuse before calling the LLM.** If no passage reaches the similarity threshold, the model never sees the question. This is cheaper and removes the chance of it guessing. The prompt also tells the model to reply with the refusal text when passages are insufficient.
- **Show only cited sources.** The answer's `[n]` markers are parsed and only those passages are displayed, so the sources match the claim.
- **Document id = hash of the file content.** Re-uploading the same file does nothing; renaming it doesn't create a duplicate.
- **Streamlit is a client of the API.** Business logic lives in `app/services/` and is reachable by anything that speaks HTTP, not tied to one UI.
- **SQLite for usage data.** One file, no extra service, enough for a pilot.

## Security and privacy

- Secrets live in `.env` (git-ignored); the API never returns raw OpenAI error text, which can contain parts of a key.
- Uploads are size-limited, must be PDFs, and filenames are stripped of path components.
- Document text is treated as untrusted: the system prompt tells the model never to follow instructions found in passages, and the evaluation includes a page with a planted instruction.
- Optional API token for the backend.
- **Privacy:** document text and questions are sent to OpenAI. Don't upload confidential documents unless your organisation's OpenAI terms allow it. Questions and answers are stored in the local SQLite usage log.

## Limitations

- No OCR: scanned PDFs are detected and rejected with a clear message.
- Text only: tables and images are not interpreted.
- Retrieval is vector-only. A question phrased very differently from the document, or a rare keyword, can be missed (hybrid keyword + vector search is the obvious next step).
- The threshold was tuned on a small set of fictional documents; on real documents it should be re-tuned with `scripts/evaluate.py`.
- Single shared index, no per-user accounts or document permissions.

## Project layout

```
app/
  api.py                 FastAPI endpoints
  config.py              settings from environment
  ui_client.py           HTTP client used by the UI
  services/
    pdf_extractor.py     page-level text extraction
    chunker.py           page-bounded chunking with overlap
    embeddings.py        OpenAI embeddings
    vector_store.py      ChromaDB storage and search
    ingestion.py         extract -> chunk -> embed -> store
    rag.py               retrieval, refusal rule, prompt, citations
    usage.py             SQLite usage and feedback
streamlit_app.py         chat and usage UI
scripts/                 sample-document generator, evaluation
eval/questions.json      evaluation questions
sample_docs/             three fictional policy PDFs
tests/                   54 tests
```

## Roadmap

- Hybrid keyword + vector search
- OCR for scanned documents
- Per-user access and document permissions
- Provider abstraction so the LLM can be swapped (OpenAI, Claude)
- Deployment on a managed platform (e.g. AWS) with monitoring
