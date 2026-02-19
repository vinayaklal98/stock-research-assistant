# Stock Research Assistant

A minimal Stock Research Assistant API that answers natural-language questions by combining:

- **RAG over PDFs** (ChromaDB vector store + sentence-transformers embeddings)
- **Text-to-SQL over a stock dataset** (SQLite + a small local HuggingFace LLM)
- **Final answer generation** (local HuggingFace chat model)

This repo is intentionally small and script-driven: you ingest data once, then query it through a single main API endpoint.

## What the project is about

The goal is to support “stock research” style questions where you might need:

- **Structured facts** (e.g., target price, dividend yield, sector) from a table
- **Unstructured context** (e.g., macro commentary, outlook, risks) from PDF reports

The system retrieves relevant PDF chunks, optionally generates and executes SQL against the `stocks` table, and then asks an LLM to produce a final answer grounded in the retrieved context.

## What the project does

- Provides a **FastAPI** service with:
    - `POST /api/query` (main flow)
    - `GET /api/health` (checks SQLite + Chroma connectivity)
- Supports ingestion via scripts:
    - Excel/CSV → SQLite `stocks` table
    - PDFs → ChromaDB collection (`data/chroma`)

## How the main flow works (`POST /api/query`)

`/api/query` is the primary entrypoint for the project.

At a high level:

1. **Receive the question** (`query`) and options (`top_k`, `run_sql`, `include_sources`, `debug`).
2. **Retrieve evidence from PDFs (RAG)**
     - Embed the query
     - Query ChromaDB for the top-k most similar chunks
3. **(Optional) Text-to-SQL + execution** (`run_sql=true`)
     - Build a schema-aware prompt for the `stocks` table
     - Generate SQL using the configured Text2SQL model
     - Validate the SQL (allowed tables) and enforce a LIMIT
     - Execute it against SQLite and collect rows
4. **Build the final LLM prompt** using:
     - the question
     - retrieved PDF chunks (and sources, if enabled)
     - SQL + SQL rows (if any)
5. **Generate a final answer** using the configured answer model.
6. **Return a structured JSON response** containing:
     - `answer`
     - `retrieved` chunks
     - `sql_result` (`sql`, `rows`, `error`)
     - optional debug fields when `debug=true`

## Setup

### Prerequisites

- **Python 3.10+**
    - (Models run via `torch` + `transformers`; CPU works but can be slow.)

### Create a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux (bash/zsh):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configuration (.env)

Settings are defined in `app/core/config.py` and can be overridden via a `.env` file.

Common environment variables:

- `DATABASE_URL` (default: `sqlite:///data/stocks.db`)
- `CHROMA_DIR` (default: `data/chroma`)
- `CHROMA_COLLECTION` (default: `macro_reports`)
- `EMBED_MODEL` (default: `BAAI/bge-small-en-v1.5`)
- `TEXT2SQL_MODEL` (default: `Qwen/Qwen3-0.6B`)
- `ANSWER_MODEL` (default: `Qwen/Qwen3-0.6B`)

Note: on first run, models may be downloaded from HuggingFace.

## Prepare data (recommended)

The API can run without ingestion, but answers will be much better if:

- the SQLite database has stock rows
- the Chroma collection contains embedded PDF chunks

### 1) Ingest Excel/CSV into SQLite

Default input is `data/raw_csv/equities.xlsx`.

```bash
python scripts/ingest_csv_to_sqlite.py --csv data/raw_csv/equities.xlsx --replace
```

This creates/updates the `stocks` table and prints an ingest summary.

### 2) Ingest PDFs into ChromaDB

Put PDFs under `data/pdfs/` and run:

```bash
python scripts/ingest_pdfs_folder.py --pdf-dir data/pdfs --verify "inflation outlook and growth risks"
```

This writes a JSON report to `data/processed/ingest_report.json` by default.

## Run the project (API server)

Start the FastAPI server with Uvicorn:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### API docs / trying endpoints

Once running, open:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

The API routes are mounted under the `/api` prefix.

## Endpoints

### `GET /api/health`

Checks the SQLite database and the Chroma collection and returns `ok` or `degraded`.

### `POST /api/query` (main)

Request body (key fields):

- `query` (string, required)
- `top_k` (1–20, default 5)
- `run_sql` (default true)
- `include_sources` (default true)
- `debug` (default false)

## Example queries + expected outputs

The **exact** `answer` text depends on your ingested data and the local models, but the response **shape** is consistent.

### Example 1 — Macro question (RAG only)

Request:

```bash
curl -X POST http://127.0.0.1:8000/api/query \
    -H "Content-Type: application/json" \
    -d '{
        "query": "What macro trends are mentioned in the reports?",
        "top_k": 3,
        "run_sql": false,
        "include_sources": true,
        "debug": false
    }'
```

Expected response (example):

```json
{
    "query": "What macro trends are mentioned in the reports?",
    "answer": "...a concise summary grounded in the retrieved PDF chunks...",
    "retrieved": [
        {
            "text": "...chunk text...",
            "source_file": "some-report.pdf",
            "page_start": 3,
            "page_end": 4,
            "distance": 0.23,
            "similarity": 0.77,
            "doc_id": "...",
            "chunk_id": "..."
        }
    ],
    "sql_result": {
        "sql": null,
        "rows": null,
        "error": null
    }
}
```

### Example 2 — Stock question (Text-to-SQL + optional RAG)

Request:

```bash
curl -X POST http://127.0.0.1:8000/api/query \
    -H "Content-Type: application/json" \
    -d '{
        "query": "What is the target price for KO US?",
        "top_k": 2,
        "run_sql": true,
        "include_sources": false,
        "debug": true
    }'
```

Expected response (example):

```json
{
    "query": "What is the target price for KO US?",
    "answer": "...mentions the target price found in SQL rows...",
    "retrieved": [],
    "sql_result": {
        "sql": "SELECT target_price FROM stocks WHERE stock_symbol = 'KO US' LIMIT 50;",
        "rows": [
            {"target_price": 0.0}
        ],
        "error": null
    },
    "debug_prompt": "...full final prompt text...",
    "debug_db_url": "sqlite:///data/stocks.db",
    "debug_db_row_count": 1234,
    "debug_chroma_dir": ".../data/chroma",
    "debug_chroma_collection": "macro_reports",
    "debug_chroma_count": 5678
}
```

Notes:

- The generated `sql` may differ from the example (the model can choose different columns/filters).
- The numeric values shown above (like `target_price` and row counts) are illustrative.

If the Text-to-SQL generation fails for any reason, you will still get a response, with `sql_result.error` filled in.

## Challenges / Limitations

- **Small local model variability**: the project uses relatively small local HuggingFace models by default, so answers can be inconsistent and not always “concrete” (wording, confidence, and even which details are surfaced can vary).
- **Text-to-SQL reasoning limits**: SQL generation is usually solid for simple lookups/aggregations, but more complex queries (multi-step logic, tricky joins, nuanced filters) generally require a stronger reasoning model and/or tighter constraints.
- **RAG limitations (chunking + context)**: this RAG setup retrieves fixed-size chunks; it can miss cross-page context, tables/figures, and long-range dependencies. Even when relevant text exists, chunk boundaries and limited context windows can reduce answer quality.
- **Hallucinations when evidence is missing**: if the database has no matching row(s) and retrieval returns weak/irrelevant chunks, the LLM may still produce a plausible-sounding answer. Treat results as “best effort” unless you see supporting rows/chunks.
- **Retrieval not always semantically correct**: vector similarity can be fooled by wording overlap, boilerplate, or domain-mismatch in embeddings. There is no re-ranker here, and PDF extraction noise can distort embeddings—so the top-k results may be “close” numerically while still being the wrong evidence.