"""
embedder.py — Generates OpenAI embeddings for text chunks.

Model  : text-embedding-3-small (1536-dim, cost-efficient, high quality)
Batches: up to EMBEDDING_BATCH_SIZE texts per API call to avoid rate limits.
Prints : a truncated preview of every embedding vector as it is generated.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Callable

from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_PREVIEW_DIMS,
)

logger = logging.getLogger("embedder")

_WS_RE = re.compile(r"\s+")


def _normalise_for_embedding(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


class EmbeddingError(RuntimeError):
    """Raised when the OpenAI embedding call fails after retries."""


def _get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise EmbeddingError(
            "OPENAI_API_KEY is not set. "
            "Export it as an environment variable before running the pipeline."
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def _format_vector_preview(vector: list[float], dims: int = EMBEDDING_PREVIEW_DIMS) -> str:
    """Return a readable preview of a vector, e.g. [0.0123, -0.0456, ..., 0.0789]"""
    head = [f"{v:+.6f}" for v in vector[:dims]]
    tail = [f"{v:+.6f}" for v in vector[-2:]]
    return f"[{', '.join(head)}, ..., {', '.join(tail)}]  dim={len(vector)}"


def _embed_batch_with_retry(
    client: OpenAI,
    texts: list[str],
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> list[list[float]]:
    """
    Call the OpenAI embeddings endpoint with exponential-backoff retry.
    Returns a list of embedding vectors in the same order as input texts.
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts,
                encoding_format="float",
            )
            # Response items are guaranteed to be in input order
            return [item.embedding for item in response.data]

        except RateLimitError:
            wait = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "Rate limit hit (attempt %d/%d) — waiting %.1fs before retry",
                attempt, max_retries, wait,
            )
            time.sleep(wait)

        except (APIConnectionError, APIError) as exc:
            wait = base_delay * attempt
            logger.error(
                "OpenAI API error on attempt %d/%d: %s — retrying in %.1fs",
                attempt, max_retries, exc, wait,
            )
            time.sleep(wait)

    raise EmbeddingError(
        f"Failed to generate embeddings after {max_retries} attempts."
    )


def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Add an 'embedding' field to every chunk dict by calling the OpenAI API.

    Args:
        chunks: List of chunk dicts (must have 'content', 'chunk_id' keys).

    Returns:
        The same list with each dict augmented with {"embedding": list[float]}.
        Chunks that fail embedding are removed from the result.
    """
    logger.info("=" * 60)
    logger.info("EMBEDDER — Generating embeddings for %d chunks", len(chunks))
    logger.info(
        "Settings — MODEL=%s  BATCH_SIZE=%d  PREVIEW_DIMS=%d",
        EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE, EMBEDDING_PREVIEW_DIMS,
    )
    logger.info("=" * 60)

    print("\n" + "━" * 70)
    print("  🔢  PHASE 3 — EMBEDDING GENERATION")
    print("━" * 70)
    print(f"  Model   : {EMBEDDING_MODEL}")
    print(f"  Chunks  : {len(chunks)}")
    print(f"  Batches : {-(-len(chunks) // EMBEDDING_BATCH_SIZE)}")
    print()

    client = _get_client()
    enriched: list[dict] = []

    total_batches = -(-len(chunks) // EMBEDDING_BATCH_SIZE)   # ceil division

    for batch_idx in range(total_batches):
        start = batch_idx * EMBEDDING_BATCH_SIZE
        end   = min(start + EMBEDDING_BATCH_SIZE, len(chunks))
        batch_chunks = chunks[start:end]
        batch_texts  = [_normalise_for_embedding(c["content"]) for c in batch_chunks]

        logger.info(
            "──────────────────────────────────────────────────────"
        )
        logger.info(
            "BATCH [%02d/%02d]  chunks %03d–%03d  (%d texts)",
            batch_idx + 1, total_batches,
            start + 1, end, len(batch_texts),
        )

        print(f"\n  📦  Batch {batch_idx + 1}/{total_batches}  "
              f"(chunks {start + 1}–{end})")
        print(f"  {'─'*66}")

        vectors = _embed_batch_with_retry(client, batch_texts)

        for local_idx, (chunk, vector) in enumerate(zip(batch_chunks, vectors)):
            global_idx = start + local_idx
            chunk_with_embedding = {**chunk, "embedding": vector}
            enriched.append(chunk_with_embedding)

            preview = _format_vector_preview(vector)

            # ── Print every embedding ──────────────────────────────────────
            print(f"\n  [{global_idx + 1:04d}] {chunk['chunk_id'][-55:]}")
            print(f"        Source : {chunk['source_url'][-60:]}")
            print(f"        Chunk# : {chunk['chunk_index']:04d}  |  "
                  f"Text length: {chunk['char_count']} chars")
            print(f"        Embed  : {preview}")
            print(f"        Text↓  : {chunk['content'][:100].replace(chr(10),' ')}…")

            logger.info(
                "  ✅ Embedded chunk [%04d/%04d] | id=…%s | dims=%d | "
                "preview=%s",
                global_idx + 1, len(chunks),
                chunk["chunk_id"][-30:],
                len(vector),
                str([round(v, 4) for v in vector[:3]]),
            )

        logger.info(
            "BATCH [%02d/%02d] complete — %d vectors generated",
            batch_idx + 1, total_batches, len(vectors),
        )
        print(f"\n  ✅  Batch {batch_idx + 1} complete — "
              f"{len(vectors)} embeddings generated")

        # Throttle between batches to avoid rate-limit errors
        if batch_idx < total_batches - 1:
            time.sleep(0.5)

    # ── Summary ───────────────────────────────────────────────────────────────
    failed = len(chunks) - len(enriched)
    print("\n" + "━" * 70)
    print(f"  ✅  Embeddings generated : {len(enriched)}")
    if failed:
        print(f"  ❌  Embedding failures   : {failed}")
    print(f"  📐  Vector dimension     : {len(enriched[0]['embedding']) if enriched else 'N/A'}")
    print("━" * 70 + "\n")

    logger.info(
        "EMBEDDER COMPLETE — %d embeddings generated, %d failures",
        len(enriched), failed,
    )
    return enriched
