"""
pipeline.py — Main orchestrator for the Sunmarke ingestion pipeline.

SETUP INSTRUCTIONS:
===================
1. Install PostgreSQL 14+ and enable pgvector:
       sudo apt install postgresql postgresql-contrib
       sudo -u postgres psql -c "CREATE DATABASE sunmarke_db;"
       sudo -u postgres psql -d sunmarke_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

2. Install Chrome + ChromeDriver (for Selenium):
       Ubuntu: sudo apt-get install -y chromium-browser chromium-chromedriver
       Or use webdriver-manager (auto-downloads): already in requirements.txt

3. Set environment variables:
       export DATABASE_URL="postgresql://postgres:password@localhost:5432/sunmarke_db"
       export OPENAI_API_KEY="sk-..."

4. Install Python dependencies:
       pip install -r requirements.txt

5. Run the pipeline:
       python pipeline.py

6. Optional env overrides (see config.py for full list):
       MAX_PAGES=50 CHUNK_SIZE=400 python pipeline.py
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime
from pathlib import Path
import importlib.util

ROOT_DIR = Path(__file__).resolve().parents[1]
for extra_path in [
    ROOT_DIR / "confg",
    ROOT_DIR / "RAG piplines",
    ROOT_DIR / "scraping",
]:
    sys.path.insert(0, str(extra_path))


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module: {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


from config import setup_logging

log_verifier_module = _load_module(
    "log_verifier_module", ROOT_DIR / "Log verifier" / "log verifier.py"
)
scraper_module = _load_module(
    "scraper_module", ROOT_DIR / "scraping" / "sunmarke_pipeline.py"
)

from chunks import chunk_pages
from embeddings import generate_embeddings
from vectordb import store_chunks, run_similarity_test

LogVerifier = log_verifier_module.LogVerifier
scrape_website = scraper_module.scrape_website

# ── Bootstrap logging FIRST, before any other imports emit logs ───────────────
logger = setup_logging()
verifier = LogVerifier()


def run_pipeline() -> None:
    """
    Full end-to-end ingestion pipeline:
      Phase 1 — Scrape sunmarke.com with Selenium + BeautifulSoup
      Phase 2 — Chunk extracted text into RAG-ready segments
      Phase 3 — Generate OpenAI embeddings for each chunk
      Phase 4 — Store chunks + embeddings in PGVector
      Phase 5 — Log verification test
    """
    start_time = time.perf_counter()
    run_ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Attach verifier BEFORE any pipeline code runs ────────────────────────
    verifier.attach()

    banner = "═" * 70
    print(f"\n{banner}")
    print(f"  🏫  SUNMARKE SCHOOL — VECTOR INGESTION PIPELINE")
    print(f"  Started : {run_ts}")
    print(f"  Log file: pipeline_run.log")
    print(banner + "\n")

    logger.info("PIPELINE START — Sunmarke ingestion pipeline — %s", run_ts)

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 1 — Scrape
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 1: SCRAPING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    try:
        pages = scrape_website()
    except Exception as exc:
        logger.exception("PHASE 1 FAILED — scraping error: %s", exc)
        print(f"\n  ❌  Scraping failed: {exc}")
        print("     Check network access and Chrome installation.")
        sys.exit(1)

    if not pages:
        logger.error("PHASE 1 — No pages scraped. Aborting pipeline.")
        print("\n  ❌  No pages were scraped. Is the website reachable?")
        sys.exit(1)

    logger.info("PHASE 1 COMPLETE — %d pages scraped", len(pages))

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 2 — Chunk
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 2: CHUNKING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    try:
        chunks = chunk_pages(pages)
    except Exception as exc:
        logger.exception("PHASE 2 FAILED — chunking error: %s", exc)
        sys.exit(1)

    if not chunks:
        logger.error("PHASE 2 — No chunks produced. Aborting pipeline.")
        sys.exit(1)

    logger.info("PHASE 2 COMPLETE — %d chunks produced", len(chunks))

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 3 — Embed
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 3: EMBEDDING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    try:
        embedded_chunks = generate_embeddings(chunks)
    except Exception as exc:
        logger.exception("PHASE 3 FAILED — embedding error: %s", exc)
        print(f"\n  ❌  Embedding failed: {exc}")
        print("     Ensure OPENAI_API_KEY is set and valid.")
        sys.exit(1)

    if not embedded_chunks:
        logger.error("PHASE 3 — No embeddings produced. Aborting pipeline.")
        sys.exit(1)

    logger.info("PHASE 3 COMPLETE — %d embeddings generated", len(embedded_chunks))

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 4 — Store in PGVector
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 4: STORAGE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    try:
        store_chunks(embedded_chunks)
    except Exception as exc:
        logger.exception("PHASE 4 FAILED — PGVector storage error: %s", exc)
        print(f"\n  ❌  Storage failed: {exc}")
        print("     Check DATABASE_URL and that pgvector extension is installed.")
        sys.exit(1)

    logger.info("PHASE 4 COMPLETE — chunks stored in PGVector")

    # ── Optional similarity smoke test ────────────────────────────────────────
    logger.info("Running similarity search smoke test…")
    try:
        # Use the first stored embedding as a self-query (should return itself first)
        sample_embedding = embedded_chunks[0]["embedding"]
        run_similarity_test(sample_embedding, top_k=3)
    except Exception as exc:
        logger.warning("Similarity test skipped: %s", exc)

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 5 — Log Verification
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 5: LOG VERIFICATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    elapsed    = time.perf_counter() - start_time
    total_chars = sum(c["char_count"] for c in embedded_chunks)

    logger.info(
        "PIPELINE COMPLETE — pages=%d  chunks=%d  embeddings=%d  "
        "chars=%d  elapsed=%.1fs",
        len(pages), len(chunks), len(embedded_chunks),
        total_chars, elapsed,
    )

    print(f"\n{'═'*70}")
    print("  📊  PIPELINE SUMMARY")
    print(f"{'═'*70}")
    print(f"  Pages scraped    : {len(pages)}")
    print(f"  Chunks produced  : {len(chunks)}")
    print(f"  Embeddings stored: {len(embedded_chunks)}")
    print(f"  Total characters : {total_chars:,}")
    print(f"  Total runtime    : {elapsed:.1f}s")
    print(f"  Log file         : pipeline_run.log")
    print(f"{'═'*70}")

    # Detach handler before verify so the final summary itself doesn't interfere
    verifier.detach()

    # Run verification — non-strict (won't crash the process on partial runs)
    all_ok = verifier.verify(strict=False)

    print(f"\n  Total log events captured : {verifier.total_captured}")
    if all_ok:
        print("  ✅  All logging checks passed — pipeline ran correctly.\n")
    else:
        print("  ⚠️   Some log checks failed — review the report above.\n")

    # Write captured log count to the log file too
    logging.getLogger("log_verifier").info(
        "Total log records captured during run: %d", verifier.total_captured
    )


if __name__ == "__main__":
    run_pipeline()
