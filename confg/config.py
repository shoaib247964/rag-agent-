"""
config.py — Central configuration for the Sunmarke ingestion pipeline.

SETUP INSTRUCTIONS:
===================
1. Install PostgreSQL and enable pgvector:
       CREATE EXTENSION IF NOT EXISTS vector;

2. Create the database:
       createdb sunmarke_db

3. Set environment variables (copy .env.example → .env):
       DATABASE_URL=postgresql://user:password@localhost:5432/sunmarke_db
       OPENAI_API_KEY=sk-...

4. Install Chrome + ChromeDriver (for Selenium):
       Ubuntu: sudo apt-get install -y chromium-browser chromium-chromedriver
       Mac:    brew install --cask google-chrome && brew install chromedriver

5. Run the pipeline:
       python pipeline.py

PGVector connection string format:
       postgresql://<user>:<password>@<host>:<port>/<dbname>
"""

import os
import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

# ── Target ────────────────────────────────────────────────────────────────────
BASE_URL        = "https://www.sunmarke.com"
MAX_PAGES       = 150          # safety cap — increase if site has more pages
REQUEST_DELAY   = 1.5          # seconds between page fetches (be polite)
PAGE_LOAD_WAIT  = 8            # seconds Selenium waits for JS to render
REQUEST_TIMEOUT = 20           # seconds for requests fallback

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "500"))          # characters per chunk
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "80"))        # overlap between consecutive chunks
MIN_CHUNK_LEN   = int(os.getenv("MIN_CHUNK_LEN", "80"))        # discard chunks shorter than this

# ── Embeddings ────────────────────────────────────────────────────────────────
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "20"))
EMBEDDING_PREVIEW_DIMS = int(os.getenv("EMBEDDING_PREVIEW_DIMS", "6"))

# ── PGVector ──────────────────────────────────────────────────────────────────
DATABASE_URL        = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/sunmarke_db"
)
_DEFAULT_DIM_BY_MODEL = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
VECTOR_DIMENSION    = int(os.getenv("VECTOR_DIMENSION", str(_DEFAULT_DIM_BY_MODEL.get(EMBEDDING_MODEL, 1536))))
TABLE_NAME          = "sunmarke_documents"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FORMAT  = "%(asctime)s | %(levelname)-8s | %(name)-18s | %(message)s"
LOG_DATE    = "%H:%M:%S"
LOG_LEVEL   = logging.INFO

def setup_logging() -> logging.Logger:
    """
    Configure the root logger with a clean, readable format.
    Returns the root 'pipeline' logger.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        datefmt=LOG_DATE,
        handlers=[
            logging.StreamHandler(sys.stdout),                         # console
            logging.FileHandler("pipeline_run.log", mode="w", encoding="utf-8"),  # file
        ],
    )
    # Silence noisy third-party loggers
    for noisy in ("urllib3", "selenium", "httpx", "httpcore",
                  "openai", "chromadb", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("pipeline")
