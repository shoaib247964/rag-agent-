# Sunmarke Voice RAG Agent (Streamlit + PGVector)

A voice + text assistant for Sunmarke School Dubai. The assistant is grounded strictly in content scraped from https://www.sunmarke.com and stored in PostgreSQL + pgvector.

## What this solution demonstrates

- **Separation of concerns**
  - UI: [app (3).py](file:///c:/Users/muham/Technical%20Assessments/app%20(3).py)
  - RAG runtime (retrieve + generate + voice): [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
  - Ingestion pipeline (scrape → chunk → embed → store): [pipline.py](file:///c:/Users/muham/Technical%20Assessments/piplines%20test/pipline.py)
  - Scraper: [sunmarke_pipeline.py](file:///c:/Users/muham/Technical%20Assessments/scraping/sunmarke_pipeline.py)
  - Chunker: [chunks.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/chunks.py)
  - Embedder: [embeddings.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/embeddings.py)
  - Vector store layer (DDL + HNSW + upsert): [vectordb.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/vectordb.py)
- **Proper error handling + edge cases**
  - DB connection checks and helpful messages: `check_db()` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
  - Robust lexical fallback when `content_tsv` column is missing: `_lexical_candidates()` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
  - Audio edge cases (very short mic input) handled in `transcribe()` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
- **Efficient chunking + retrieval**
  - Boilerplate removal, dedupe, stable chunk IDs, title-aware chunks: [chunks.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/chunks.py)
  - Hybrid retrieval (vector + lexical + keyword scoring): `_retrieve()` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
  - HNSW index in pgvector for fast ANN search: [vectordb.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/vectordb.py)
- **Appropriate prompt engineering**
  - Strict grounding rules + deterministic out-of-scope response: `SYSTEM_PROMPT` + `OUT_OF_SCOPE_MSG` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
- **Secure API key management**
  - Secrets via environment variables / `.env` (never hard-coded). See [.env.example](file:///c:/Users/muham/Technical%20Assessments/.env.example)
- **Clean architecture**
  - Separate ingestion runtime from query runtime; database access is isolated; UI only calls high-level functions.

## Architecture (How it works)

### Runtime request flow (Voice/Text → Answer + Streaming Audio)

```mermaid
flowchart LR
  UI[Streamlit UI\n(app (3).py)] -->|voice bytes| STT[Whisper STT\n(rag.transcribe)]
  UI -->|typed query| Q[Query text]
  STT --> Q
  Q --> EMB[Embed query\n(OpenAI embeddings)]
  EMB --> RET[Hybrid retrieval\nPGVector + lexical + keyword]
  RET --> CTX[Context builder\n(top-k chunks)]
  CTX --> LLM[LLM generation\n(streaming)]
  LLM -->|text deltas| UI
  LLM -->|sentence chunks| TTS[OpenAI TTS chunking]
  TTS -->|audio chunks| UI
```

**Notes**
- Text is streamed token-by-token to the UI for responsiveness.
- Audio is produced in chunks as soon as sentence-like boundaries are detected, so voice begins playing before the full answer finishes.

### Ingestion flow (Website → PGVector)

```mermaid
flowchart TB
  START[Start ingest] --> SCRAPE[Scrape website\n(selenium -> requests fallback)]
  SCRAPE --> EXTRACT[Extract text + title\n(strip nav/footer/scripts)]
  EXTRACT --> CLEAN[Clean + dedupe boilerplate lines]
  CLEAN --> CHUNK[Chunk pages\n(overlap + semantic separators)]
  CHUNK --> EMBED[Embed chunks\n(OpenAI embeddings)]
  EMBED --> STORE[Upsert into PostgreSQL + pgvector\n(HNSW index)]
  STORE --> DONE[Ready for queries]
```

## Repository layout

- App entry: [app.py](file:///c:/Users/muham/Technical%20Assessments/app.py) (loads [app (3).py](file:///c:/Users/muham/Technical%20Assessments/app%20(3).py))
- RAG runtime:
  - [RAG piplines/rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py)
- Ingestion pipeline:
  - Orchestrator: [piplines test/pipline.py](file:///c:/Users/muham/Technical%20Assessments/piplines%20test/pipline.py)
  - Scraper: [scraping/sunmarke_pipeline.py](file:///c:/Users/muham/Technical%20Assessments/scraping/sunmarke_pipeline.py)
  - Chunker: [RAG piplines/chunks.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/chunks.py)
  - Embedder: [RAG piplines/embeddings.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/embeddings.py)
  - Vector store: [RAG piplines/vectordb.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/vectordb.py)
- Tests:
  - App/RAG tests: [test_voice_first.py](file:///c:/Users/muham/Technical%20Assessments/test_voice_first.py)

## Retrieval strategy (Efficient + resilient)

This project uses **hybrid retrieval**:
- **Vector search (pgvector)**: cosine similarity over embeddings (fast HNSW index).
- **Lexical search**: PostgreSQL full-text search (tsvector/tsquery) for exact terms like “fees”, “AED”, “IGCSE”.
- **Keyword fallback**: LIKE-based keyword scoring when term matching is helpful.

The results are fused and reranked in `_retrieve()` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py).

## Chunking strategy (Strong chunk quality)

Chunking is designed to prevent “lost” answers for topics like admissions/facilities/sports:
- Noise removal: nav/footer boilerplate and repeated template lines are filtered.
- Title-aware chunks: page title is prepended to improve semantic signal.
- Overlapping chunks: prevents boundary loss (important for requirements lists and fee tables).
- Stable chunk IDs (hash-based): safer upserts and avoids drift across ingest runs.

Implementation: [chunks.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/chunks.py)

## Prompt engineering (Grounded answers only)

The model is forced to:
- Answer **only** from provided context.
- Return a single fixed out-of-scope sentence when context is insufficient.
- Avoid invented facts (especially fees, dates, phone numbers).

See `SYSTEM_PROMPT` and `OUT_OF_SCOPE_MSG` in [rag.py](file:///c:/Users/muham/Technical%20Assessments/RAG%20piplines/rag.py).

## Security (API keys and secrets)

- Do not commit `.env` (ignored via [.gitignore](file:///c:/Users/muham/Technical%20Assessments/.gitignore)).
- Configure secrets via environment variables or `.env`.
- Template: [.env.example](file:///c:/Users/muham/Technical%20Assessments/.env.example)

Required:
- `OPENAI_API_KEY`
- `DATABASE_URL`

Optional:
- `OPENAI_TTS_MODEL`, `OPENAI_TTS_VOICE`, `OPENAI_TTS_FORMAT`, `OPENAI_TTS_SPEED`
- `EMBEDDING_MODEL`
- `RESET_TABLE`, `MAX_PAGES`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MIN_CHUNK_LEN`

## Run (Local)

1. Create `.env` (copy from `.env.example`) and set:
   - `OPENAI_API_KEY`
   - `DATABASE_URL`
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

## Ingest website content into PGVector

This scrapes the website, chunks pages, generates embeddings, and stores them in PostgreSQL + pgvector.

```bash
python "piplines test/pipline.py"
```

Recommended one-time rebuild (fresh DB contents):
- `RESET_TABLE=1`
- `CHUNK_SIZE=650`
- `CHUNK_OVERLAP=120`
- `MIN_CHUNK_LEN=120`

## Run with Docker Compose

1. Create `.env` and set `OPENAI_API_KEY`
2. Start DB + app:

```bash
docker compose up --build
```

3. Ingest (optional):

```bash
docker compose --profile ingest run --rm ingest
```

## Testing

```bash
python test_voice_first.py
```

## Troubleshooting

- “no configuration file provided” (docker compose): run from the folder that contains [docker-compose.yml](file:///c:/Users/muham/Technical%20Assessments/docker-compose.yml).
- “dockerDesktopLinuxEngine pipe not found”: Docker Desktop is not running or Linux containers engine is not enabled.
- DB schema mismatch (missing columns): run ingestion again (optionally `RESET_TABLE=1`).
