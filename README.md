# Sunmarke Voice RAG Agent

Streamlit voice + text assistant backed by a PGVector knowledge base built from sunmarke.com.

## Run (local)

1. Create `.env` (see `.env.example`)
2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Start the app

```bash
streamlit run app.py
```

## Ingest website content into PGVector

This scrapes the website, chunks pages, generates embeddings, and stores them in PostgreSQL + pgvector.

```bash
python "piplines test/pipline.py"
```

Optional env overrides:
- `RESET_TABLE=1` (truncate table before ingest)
- `MAX_PAGES=150`
- `CHUNK_SIZE=650`
- `CHUNK_OVERLAP=120`
- `MIN_CHUNK_LEN=120`

## Run with Docker Compose

1. Create `.env` and set `OPENAI_API_KEY`
2. Start DB + app

```bash
docker compose up --build
```

3. Ingest (optional)

```bash
docker compose --profile ingest run --rm ingest
```
