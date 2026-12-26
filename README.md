# Context-Aware RAG

Context-Aware RAG is a local document question-answering application. It ingests research documents, retrieves and reranks supporting passages, and uses a local Ollama model to generate answers with source citations and verification.

## Features

- Upload PDF, DOCX, HTML, HTM, and TXT documents (up to 20 MB per file).
- Extract text from documents and use Tesseract OCR as a fallback for scanned PDF pages.
- Chunk and embed document passages with `sentence-transformers/all-MiniLM-L6-v2`, then index them with FAISS.
- Combine dense and BM25 retrieval, cross-encoder reranking, and context-aware evidence selection.
- Ask questions about selected documents, inspect sources, and compare multiple documents.
- Generate and verify answers locally through Ollama. The default answer and verifier model is `llama3.2:3b`.

## Requirements

- Python 3.10 or newer.
- Node.js and npm for the web frontend.
- Ollama with the configured answer model available locally.
- Tesseract OCR for scanned PDF pages.

The backend dependencies are not currently pinned in a checked-in requirements file. Install the packages used by the API, ingestion pipeline, retrieval system, and tests:

```powershell
python -m pip install fastapi "uvicorn[standard]" python-multipart numpy faiss-cpu sentence-transformers rank-bm25 pymupdf python-docx beautifulsoup4 pillow pytesseract pytest
```

For OCR, install Tesseract separately and make it available on `PATH`. On Windows, the document loader also recognizes the default installation path `C:\Program Files\Tesseract-OCR\tesseract.exe`.

## Run locally

### 1. Prepare the backend

From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the backend dependencies listed above, then start the API:

```powershell
python -m uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

The API health check is at `http://127.0.0.1:8000/health`, and interactive API documentation is at `http://127.0.0.1:8000/docs`.

### 2. Start Ollama

Make sure the Ollama service is running at `http://127.0.0.1:11434` and fetch the default model if needed:

```powershell
ollama pull llama3.2:3b
```

The default answer and verifier model names can be overridden with `RAG_ANSWER_MODEL` and `RAG_VERIFIER_MODEL`. The frontend workspace settings can also select configured local model names.

### 3. Start the frontend

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). The frontend connects to the API at `http://127.0.0.1:8000` by default. To use the Vite development proxy instead, set `VITE_API_URL=/api`; `VITE_API_PROXY_TARGET` changes the proxy target.

## Use the API

- `GET /health` — check API availability.
- `POST /upload` — upload and index a document.
- `GET /documents` — list indexed uploads.
- `POST /ask` — ask a question across the workspace, optionally restricting it to selected uploads.
- `POST /ask-upload/{upload_id}` — ask a question about one uploaded document.
- `GET` and `PUT /settings` — read and update workspace settings.
- `GET /models` — list locally available Ollama models.

See `/docs` while the API is running for request and response schemas, and for document detail and deletion endpoints.

## Ingest a local document collection

Place supported source documents in `data/raw/`, then run these commands from the repository root:

```powershell
python -m src.ingestion.run_pipeline
python -m src.ingestion.build_bm25_corpus
```

The ingestion pipeline writes structured records and a FAISS index with metadata under `data/processed/`. The BM25 corpus builder prepares the matching lexical corpus. See [the ingestion guide](src/ingestion/README.md) for output details and ID compatibility.

The web application also supports uploading documents directly; uploaded documents and their indexes are stored under `data/uploads/`.

## Tests and frontend checks

Run the Python tests from the repository root:

```powershell
python -m pytest -q
```

Run frontend checks from `frontend/`:

```powershell
npm run lint
npm run build
```

## Project layout

```text
src/
  api.py                 FastAPI endpoints
  ingestion/             Document extraction, chunk records, and indexing
  chunking/              Dynamic and structure-aware chunking
  retrieval/             Hybrid retrieval, reranking, and evidence selection
  generation/            Ollama-backed grounded answer generation
  evaluation/             Retrieval and answer evaluation tools
frontend/                 React and Vite application
tests/                    Python tests and evaluation scripts
docs/                     Module documentation
data/raw/                 Local source documents for batch ingestion
data/processed/           Generated records and indexes
data/uploads/             Documents uploaded through the API
```
