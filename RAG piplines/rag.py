"""
rag.py — Complete RAG backend for the Sunmarke Voice Agent.

Responsibilities:
  • PGVector similarity search (retrieve relevant school content)
  • OpenAI text-embedding-3-small  (embed the user query)
  • OpenAI GPT-4o                  (generate grounded answer)
  • Whisper-1                      (transcribe voice → text)
  • OpenAI text-to-speech          (synthesize answer → MP3 bytes)
  • Graceful out-of-scope handling (no hallucination)

Environment variables required (.env):
  DATABASE_URL      postgresql://user:pass@host:5432/dbname
  OPENAI_API_KEY    sk-proj-...
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import time
import queue
import threading
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import psycopg2
import psycopg2.extras
from contextlib import contextmanager
from pgvector.psycopg2 import register_vector

from openai import OpenAI, APIError, RateLimitError
from dotenv import load_dotenv

# ── Bootstrap ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rag")

# ── Configuration ─────────────────────────────────────────────────────────────
DATABASE_URL        = os.environ.get("DATABASE_URL", "")
OPENAI_API_KEY      = os.environ.get("OPENAI_API_KEY", "")
OPENAI_TTS_MODEL    = os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_TTS_VOICE    = os.environ.get("OPENAI_TTS_VOICE", "alloy")
OPENAI_TTS_FORMAT   = os.environ.get("OPENAI_TTS_FORMAT", "mp3")
OPENAI_TTS_SPEED    = float(os.environ.get("OPENAI_TTS_SPEED", "1.0"))

EMBED_MODEL   = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL    = "gpt-4o"
WHISPER_MODEL = "whisper-1"
CHAT_TEMP     = 0.2           # low temperature → factual, grounded answers
MAX_TOKENS    = 600
TOP_K         = 5             # chunks to retrieve per query
VECTOR_CANDIDATES = 12
LEXICAL_CANDIDATES = 12
SIM_THRESHOLD = 0.68          # cosine similarity minimum; below = out of scope
HARD_OOS_THRESHOLD = 0.45
TABLE_NAME    = "sunmarke_documents"

QUERY_SYNONYMS = {
    "admission": ["admissions", "apply", "application", "enrol", "enrollment"],
    "admissions": ["admission", "apply", "application", "enrol", "enrollment"],
    "fee": ["fees", "tuition"],
    "fees": ["fee", "tuition"],
    "curriculum": ["pathway", "course", "courses"],
    "facilities": ["facility", "campus"],
    "igcse": ["gcse", "key stage 4", "year 10", "year 11"],
}

# Exact message the LLM must return when context is insufficient
OUT_OF_SCOPE_MSG = (
    "I'm sorry, I don't have specific information about that on the "
    "Sunmarke website. Please contact the school directly at "
    "https://www.sunmarke.com/contact or call their admissions team."
)

# ── System prompt (strict grounding) ─────────────────────────────────────────
SYSTEM_PROMPT = f"""You are a helpful, friendly admissions assistant for Sunmarke School Dubai.

STRICT RULES — follow without exception:
1. Answer ONLY using the CONTEXT passages provided below. Never use outside knowledge.
2. If the answer cannot be found in the context, respond with EXACTLY this sentence and nothing else:
   "{OUT_OF_SCOPE_MSG}"
3. Be concise, warm, and professional. Prefer bullet points for lists.
4. For fees, dates, and entry requirements: be precise and quote the context directly.
5. Never invent facts, phone numbers, or statistics not in the context.
6. Keep answers under 150 words unless the question genuinely requires more detail.
"""


# ─────────────────────────────────────────────────────────────────────────────
# CLIENT FACTORIES  (lazy singletons — created once, reused)
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _openai() -> OpenAI:
    if not OPENAI_API_KEY:
        raise EnvironmentError("OPENAI_API_KEY is not set in .env")
    log.info("OpenAI client initialised.")
    return OpenAI(api_key=OPENAI_API_KEY)


@lru_cache(maxsize=1)
def _tts_settings() -> tuple[str, str, str, float]:
    if not OPENAI_TTS_MODEL:
        raise EnvironmentError("OPENAI_TTS_MODEL is not set in .env")
    if not OPENAI_TTS_VOICE:
        raise EnvironmentError("OPENAI_TTS_VOICE is not set in .env")
    if not OPENAI_TTS_FORMAT:
        raise EnvironmentError("OPENAI_TTS_FORMAT is not set in .env")
    return OPENAI_TTS_MODEL, OPENAI_TTS_VOICE, OPENAI_TTS_FORMAT, OPENAI_TTS_SPEED


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def _db() -> Iterator[psycopg2.extensions.connection]:
    """Short-lived PGVector connection context manager."""
    if not DATABASE_URL:
        raise EnvironmentError("DATABASE_URL is not set in .env")
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    register_vector(conn)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def check_db() -> tuple[bool, str]:
    """
    Verify database connectivity and pgvector availability.
    Returns (ok: bool, message: str).
    """
    try:
        with _db() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version()")
                pg_ver = cur.fetchone()[0].split(",")[0]
                cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname='vector'"
                )
                row = cur.fetchone()
                pv_ver = row[0] if row else None

                if not pv_ver:
                    return False, "pgvector extension not found. Run: CREATE EXTENSION IF NOT EXISTS vector;"

                cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                count = cur.fetchone()[0]

        msg = f"✅ {pg_ver} | pgvector {pv_ver} | {count:,} chunks in DB"
        log.info("DB check passed — %s", msg)
        return True, msg

    except psycopg2.OperationalError as exc:
        msg = f"❌ Cannot connect to PostgreSQL: {exc}"
        log.error(msg)
        return False, msg
    except psycopg2.errors.UndefinedTable:
        return False, (
            f"❌ Table '{TABLE_NAME}' does not exist. "
            "Run the ingestion pipeline first (python pipeline.py)."
        )
    except Exception as exc:
        return False, f"❌ DB error: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — SPEECH TO TEXT  (Whisper)
# ─────────────────────────────────────────────────────────────────────────────

def transcribe(audio_bytes: bytes, mime: str = "audio/wav") -> str:
    """
    Transcribe raw audio bytes using OpenAI Whisper-1.

    Args:
        audio_bytes : raw audio data from the Streamlit audio recorder
        mime        : audio mime type (audio/wav by default)

    Returns:
        Transcribed text string.

    Raises:
        ValueError  : if audio is too short / empty
        RuntimeError: on API failure
    """
    if len(audio_bytes) < 1000:
        raise ValueError("Audio recording is too short. Please speak clearly and try again.")

    log.info("Transcribing %d bytes of audio via Whisper-1...", len(audio_bytes))
    t0 = time.perf_counter()

    # Whisper expects a file-like object with a .name attribute
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "recording.wav"

    try:
        result = _openai().audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=audio_file,
            language="en",
            response_format="text",
        )
    except RateLimitError:
        raise RuntimeError("OpenAI rate limit hit. Please wait a moment and try again.")
    except APIError as exc:
        raise RuntimeError(f"Whisper API error: {exc}")

    text = str(result).strip()
    if not text:
        raise ValueError("Whisper returned empty transcription. Please speak more clearly.")

    elapsed = time.perf_counter() - t0
    log.info("Transcription complete in %.2fs: %r", elapsed, text[:80])
    return text


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — EMBED QUERY
# ─────────────────────────────────────────────────────────────────────────────

def _embed(text: str) -> list[float]:
    """Return a 1536-dim embedding vector for the given text."""
    log.info("Embedding query: %r", text[:60])
    response = _openai().embeddings.create(
        model=EMBED_MODEL,
        input=text.strip().replace("\n", " "),
    )
    return response.data[0].embedding


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — RETRIEVE RELEVANT CHUNKS  (PGVector cosine similarity)
# ─────────────────────────────────────────────────────────────────────────────

def _query_terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    stop_words = {
        "a", "an", "the", "and", "or", "to", "for", "of", "in", "on", "at",
        "is", "are", "do", "does", "how", "what", "which", "please", "me",
        "about", "tell", "can", "you", "school",
    }
    filtered = [token for token in tokens if len(token) > 2 and token not in stop_words]
    expanded: list[str] = []
    for token in filtered:
        expanded.append(token)
        expanded.extend(QUERY_SYNONYMS.get(token, []))
    deduped: list[str] = []
    for term in expanded:
        if term not in deduped:
            deduped.append(term)
    return deduped or [text.strip().lower()]


def _vector_candidates(query_embedding: list[float], limit: int) -> list[dict]:
    sql = f"""
        SELECT
            chunk_id,
            content,
            source_url,
            1 - (embedding <=> %s::vector) AS vector_score
        FROM   {TABLE_NAME}
        ORDER  BY embedding <=> %s::vector
        LIMIT  %s
    """
    with _db() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (query_embedding, query_embedding, limit))
            return [dict(row) for row in cur.fetchall()]


def _lexical_candidates(query_text: str, limit: int) -> list[dict]:
    query_terms = _query_terms(query_text)
    search_text = " ".join(query_terms)
    sql_with_tsv = f"""
        SELECT
            chunk_id,
            content,
            source_url,
            ts_rank_cd(
                coalesce(content_tsv, to_tsvector('english', content)),
                websearch_to_tsquery('english', %s)
            ) AS lexical_score
        FROM {TABLE_NAME}
        WHERE coalesce(content_tsv, to_tsvector('english', content)) @@ websearch_to_tsquery('english', %s)
        ORDER BY lexical_score DESC, char_count DESC
        LIMIT %s
    """
    sql_fallback = f"""
        SELECT
            chunk_id,
            content,
            source_url,
            ts_rank_cd(
                to_tsvector('english', content),
                websearch_to_tsquery('english', %s)
            ) AS lexical_score
        FROM {TABLE_NAME}
        WHERE to_tsvector('english', content) @@ websearch_to_tsquery('english', %s)
        ORDER BY lexical_score DESC, char_count DESC
        LIMIT %s
    """
    with _db() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            try:
                cur.execute(sql_with_tsv, (search_text, search_text, limit))
            except psycopg2.Error as exc:
                if getattr(exc, "pgcode", None) == "42703" and "content_tsv" in str(exc):
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    cur.execute(sql_fallback, (search_text, search_text, limit))
                else:
                    raise
            return [dict(row) for row in cur.fetchall()]


def _keyword_candidates(query_text: str, limit: int) -> list[dict]:
    query_terms = _query_terms(query_text)
    like_terms = [term for term in query_terms if len(term) >= 3]
    if not like_terms:
        return []

    score_clause = " + ".join(["CASE WHEN lower(content) LIKE %s THEN 1 ELSE 0 END"] * len(like_terms))
    sql = f"""
        SELECT
            chunk_id,
            content,
            source_url,
            ({score_clause})::float / %s AS keyword_score
        FROM {TABLE_NAME}
        WHERE ({score_clause}) > 0
        ORDER BY keyword_score DESC, char_count DESC
        LIMIT %s
    """
    like_params = [f"%{term.lower()}%" for term in like_terms]
    params = like_params + [max(len(like_terms), 1)] + like_params + [limit]
    with _db() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]


def _retrieve(query_embedding: list[float], query_text: str) -> list[dict]:
    log.info(
        "Running hybrid retrieval (vector=%d lexical=%d top_k=%d threshold=%.2f)...",
        VECTOR_CANDIDATES, LEXICAL_CANDIDATES, TOP_K, SIM_THRESHOLD,
    )
    vector_rows = _vector_candidates(query_embedding, VECTOR_CANDIDATES)
    lexical_rows = _lexical_candidates(query_text, LEXICAL_CANDIDATES)
    keyword_rows = _keyword_candidates(query_text, LEXICAL_CANDIDATES)

    fused: dict[str, dict] = {}

    for rank, row in enumerate(vector_rows, start=1):
        entry = fused.setdefault(
            row["chunk_id"],
            {
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "source_url": row["source_url"],
                "score": 0.0,
                "vector_score": 0.0,
                "lexical_score": 0.0,
                "keyword_score": 0.0,
            },
        )
        entry["vector_score"] = float(row["vector_score"] or 0.0)
        entry["score"] += 1.0 / (40 + rank)

    for rank, row in enumerate(lexical_rows, start=1):
        entry = fused.setdefault(
            row["chunk_id"],
            {
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "source_url": row["source_url"],
                "score": 0.0,
                "vector_score": 0.0,
                "lexical_score": 0.0,
                "keyword_score": 0.0,
            },
        )
        entry["lexical_score"] = float(row["lexical_score"] or 0.0)
        entry["score"] += 1.0 / (40 + rank)

    for rank, row in enumerate(keyword_rows, start=1):
        entry = fused.setdefault(
            row["chunk_id"],
            {
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "source_url": row["source_url"],
                "score": 0.0,
                "vector_score": 0.0,
                "lexical_score": 0.0,
                "keyword_score": 0.0,
            },
        )
        entry["keyword_score"] = float(row["keyword_score"] or 0.0)
        entry["score"] += 1.0 / (30 + rank)

    results = sorted(
        fused.values(),
        key=lambda item: (
            item["score"],
            item["keyword_score"],
            item["lexical_score"],
            item["vector_score"],
        ),
        reverse=True,
    )[:TOP_K]

    log.info(
        "Retrieved %d fused chunks (best hybrid=%.3f vector=%.3f lexical=%.3f keyword=%.3f)",
        len(results),
        results[0]["score"] if results else 0.0,
        results[0]["vector_score"] if results else 0.0,
        results[0]["lexical_score"] if results else 0.0,
        results[0]["keyword_score"] if results else 0.0,
    )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — BUILD PROMPT & GENERATE ANSWER  (GPT-4o)
# ─────────────────────────────────────────────────────────────────────────────

def _build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    if not chunks:
        return "(No relevant content found in the Sunmarke knowledge base.)"
    sections = []
    for i, c in enumerate(chunks, 1):
        sections.append(
            f"[Source {i} — {c['source_url']}]\n{c['content']}"
        )
    return "\n\n---\n\n".join(sections)


def _generate(query: str, chunks: list[dict]) -> tuple[str, list[str]]:
    """
    Call GPT-4o with the query + retrieved context.

    Returns:
        answer      : LLM-generated answer string
        source_urls : deduplicated list of source page URLs used
    """
    best_vector = max((float(c.get("vector_score", c.get("score", 0.0))) for c in chunks), default=0.0)
    best_lexical = max((float(c.get("lexical_score", 0.0)) for c in chunks), default=0.0)
    best_keyword = max((float(c.get("keyword_score", 0.0)) for c in chunks), default=0.0)
    if not chunks or (best_vector < HARD_OOS_THRESHOLD and best_lexical <= 0.0 and best_keyword <= 0.0):
        return OUT_OF_SCOPE_MSG, []

    context = _build_context(chunks)
    user_msg = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        f"ANSWER:"
    )

    log.info("Calling %s (temp=%.1f, max_tokens=%d)...", CHAT_MODEL, CHAT_TEMP, MAX_TOKENS)
    t0 = time.perf_counter()

    response = _openai().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        temperature=CHAT_TEMP,
        max_tokens=MAX_TOKENS,
    )
    answer  = response.choices[0].message.content.strip()
    elapsed = time.perf_counter() - t0

    in_scope    = OUT_OF_SCOPE_MSG[:40] not in answer
    source_urls = list({c["source_url"] for c in chunks}) if in_scope else []

    log.info(
        "GPT-4o responded in %.2fs — in_scope=%s tokens_used=%d",
        elapsed, in_scope,
        response.usage.total_tokens if response.usage else 0,
    )
    return answer, source_urls


def _generate_stream(
    query: str,
    chunks: list[dict],
    on_delta=None,
) -> tuple[str, list[str]]:
    best_vector = max((float(c.get("vector_score", c.get("score", 0.0))) for c in chunks), default=0.0)
    best_lexical = max((float(c.get("lexical_score", 0.0)) for c in chunks), default=0.0)
    best_keyword = max((float(c.get("keyword_score", 0.0)) for c in chunks), default=0.0)
    if not chunks or (best_vector < HARD_OOS_THRESHOLD and best_lexical <= 0.0 and best_keyword <= 0.0):
        if on_delta:
            on_delta(OUT_OF_SCOPE_MSG)
        return OUT_OF_SCOPE_MSG, []

    context = _build_context(chunks)
    user_msg = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        f"ANSWER:"
    )

    log.info("Streaming %s (temp=%.1f, max_tokens=%d)...", CHAT_MODEL, CHAT_TEMP, MAX_TOKENS)
    t0 = time.perf_counter()
    stream = _openai().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=CHAT_TEMP,
        max_tokens=MAX_TOKENS,
        stream=True,
    )

    parts: list[str] = []
    for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        parts.append(delta)
        if on_delta:
            on_delta("".join(parts))

    answer = "".join(parts).strip()
    elapsed = time.perf_counter() - t0
    in_scope = OUT_OF_SCOPE_MSG[:40] not in answer
    source_urls = list({c["source_url"] for c in chunks}) if in_scope else []
    log.info("Streaming complete in %.2fs — in_scope=%s", elapsed, in_scope)
    return answer, source_urls


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — TEXT TO SPEECH  (OpenAI)
# ─────────────────────────────────────────────────────────────────────────────

def synthesize(text: str, max_chars: int = 2000) -> bytes:
    """
    Convert answer text to audio bytes using OpenAI TTS.

    Args:
        text      : answer text to speak
        max_chars : safety cap to stay within free-tier limits

    Returns:
        Raw MP3 bytes ready for st.audio()

    Raises:
        RuntimeError on API failure
    """
    if not text:
        raise ValueError("Cannot synthesize empty text.")

    model, voice, fmt, speed = _tts_settings()

    max_chars = min(int(max_chars), 4096)
    speak_text = text[:max_chars]
    if len(text) > max_chars:
        speak_text += "…"
        log.warning("TTS text truncated to %d chars.", max_chars)

    log.info(
        "Synthesizing %d chars via OpenAI TTS (model=%s voice=%s)...",
        len(speak_text), model, voice,
    )
    t0 = time.perf_counter()

    try:
        response = _openai().audio.speech.create(
            model=model,
            voice=voice,
            input=speak_text,
            response_format=fmt,
            speed=speed,
        )
        if hasattr(response, "read"):
            audio_bytes = response.read()
        elif hasattr(response, "content"):
            audio_bytes = response.content
        else:
            audio_bytes = bytes(response)

    except Exception as exc:
        raise RuntimeError(f"OpenAI TTS failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info("TTS complete in %.2fs — %d bytes.", elapsed, len(audio_bytes))
    return audio_bytes


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API — single entry point called by app.py
# ─────────────────────────────────────────────────────────────────────────────

def answer_query_as_audio(query: str) -> dict:
    result = answer_query(query)
    t0 = time.perf_counter()
    if result["error"]:
        return result

    try:
        audio = synthesize(result["answer"])
        result["audio"] = audio
    except Exception as exc:
        result["error"] = f"Voice synthesis failed: {exc}"
        log.warning("VOICE-FIRST STEP 3 ⚠️ %s", exc)

    result["audio_latency_s"] = time.perf_counter() - t0
    result["latency_s"] = (result.get("text_latency_s") or 0.0) + result["audio_latency_s"]
    if result["audio"] is not None:
        log.info(
            "VOICE-FIRST COMPLETE — in_scope=%s chunks=%d latency=%.2fs",
            result["in_scope"],
            result["chunks_found"],
            result["latency_s"],
        )
    return result


def answer_query(query: str) -> dict:
    return stream_answer_query(query)


def stream_answer_query(query: str, on_delta=None) -> dict:
    result: dict = {
        "answer": "",
        "audio": None,
        "sources": [],
        "in_scope": False,
        "chunks_found": 0,
        "error": None,
        "latency_s": None,
        "text_latency_s": None,
        "audio_latency_s": None,
    }
    t0 = time.perf_counter()

    try:
        query_vec = _embed(query)
        chunks = _retrieve(query_vec, query)
        result["chunks_found"] = len(chunks)
    except Exception as exc:
        result["error"] = f"Knowledge base retrieval failed: {exc}"
        log.error("STREAM STEP 1 ❌ %s", exc)
        return result

    try:
        answer, sources = _generate_stream(query, chunks, on_delta=on_delta)
        result["answer"] = answer
        result["sources"] = sources
        result["in_scope"] = OUT_OF_SCOPE_MSG[:40] not in answer
    except Exception as exc:
        result["error"] = f"Answer generation failed: {exc}"
        log.error("STREAM STEP 2 ❌ %s", exc)
        return result

    result["text_latency_s"] = time.perf_counter() - t0
    result["latency_s"] = result["text_latency_s"]
    return result


def stream_answer_and_audio(
    query: str,
    *,
    on_text_delta=None,
    on_audio_chunk=None,
    tts_min_chars: int = 80,
    tts_max_chars: int = 260,
) -> dict:
    result: dict = {
        "answer": "",
        "sources": [],
        "in_scope": False,
        "chunks_found": 0,
        "error": None,
        "text_latency_s": None,
        "audio_chunks": 0,
    }
    t0 = time.perf_counter()

    try:
        query_vec = _embed(query)
        chunks = _retrieve(query_vec, query)
        result["chunks_found"] = len(chunks)
    except Exception as exc:
        result["error"] = f"Knowledge base retrieval failed: {exc}"
        log.error("STREAM+AUDIO STEP 1 ❌ %s", exc)
        return result

    best_vector = max((float(c.get("vector_score", c.get("score", 0.0))) for c in chunks), default=0.0)
    best_lexical = max((float(c.get("lexical_score", 0.0)) for c in chunks), default=0.0)
    best_keyword = max((float(c.get("keyword_score", 0.0)) for c in chunks), default=0.0)
    if not chunks or (best_vector < HARD_OOS_THRESHOLD and best_lexical <= 0.0 and best_keyword <= 0.0):
        result["answer"] = OUT_OF_SCOPE_MSG
        result["in_scope"] = False
        if on_text_delta:
            on_text_delta(OUT_OF_SCOPE_MSG)
        result["text_latency_s"] = time.perf_counter() - t0
        return result

    context = _build_context(chunks)
    user_msg = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        f"ANSWER:"
    )

    sentence_q: queue.Queue[str | None] = queue.Queue()
    audio_q: queue.Queue[bytes] = queue.Queue()

    def _tts_worker() -> None:
        while True:
            item = sentence_q.get()
            if item is None:
                return
            try:
                audio_q.put(synthesize(item))
            except Exception:
                continue

    worker = threading.Thread(target=_tts_worker, daemon=True)
    worker.start()

    def _flush_audio_queue() -> None:
        while True:
            try:
                audio_bytes = audio_q.get_nowait()
            except queue.Empty:
                return
            result["audio_chunks"] += 1
            if on_audio_chunk:
                on_audio_chunk(audio_bytes, result["audio_chunks"])

    def _pop_tts_chunk(buf: str) -> tuple[str | None, str]:
        if len(buf) < tts_min_chars:
            return None, buf
        last = max(buf.rfind("."), buf.rfind("!"), buf.rfind("?"))
        if last != -1:
            cut = last + 1
            chunk = buf[:cut].strip()
            rest = buf[cut:].lstrip()
            if chunk:
                return chunk, rest
            return None, rest
        if len(buf) >= tts_max_chars:
            cut = tts_max_chars
            chunk = buf[:cut].strip()
            rest = buf[cut:].lstrip()
            if chunk:
                return chunk, rest
        return None, buf

    log.info("Streaming+audio %s (temp=%.1f, max_tokens=%d)...", CHAT_MODEL, CHAT_TEMP, MAX_TOKENS)
    try:
        stream = _openai().chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=CHAT_TEMP,
            max_tokens=MAX_TOKENS,
            stream=True,
        )
        parts: list[str] = []
        tts_buffer = ""
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                _flush_audio_queue()
                continue
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                _flush_audio_queue()
                continue

            parts.append(delta)
            tts_buffer += delta

            full_text = "".join(parts)
            result["answer"] = full_text
            if on_text_delta:
                on_text_delta(full_text)

            while True:
                chunk_text, tts_buffer = _pop_tts_chunk(tts_buffer)
                if not chunk_text:
                    break
                sentence_q.put(chunk_text)

            _flush_audio_queue()

        if tts_buffer.strip():
            sentence_q.put(tts_buffer.strip())
        sentence_q.put(None)
        worker.join(timeout=10)
        _flush_audio_queue()

        answer = "".join(parts).strip()
        result["answer"] = answer
        in_scope = OUT_OF_SCOPE_MSG[:40] not in answer
        result["in_scope"] = in_scope
        result["sources"] = list({c["source_url"] for c in chunks}) if in_scope else []
    except Exception as exc:
        result["error"] = f"Answer generation failed: {exc}"
        log.error("STREAM+AUDIO STEP 2 ❌ %s", exc)
    finally:
        try:
            sentence_q.put(None)
        except Exception:
            pass

    result["text_latency_s"] = time.perf_counter() - t0
    return result


def run_voice_only_rag(audio_bytes: bytes) -> dict:
    result = {
        "transcript": "",
        "answer": "",
        "audio": None,
        "sources": [],
        "in_scope": False,
        "chunks_found": 0,
        "error": None,
        "latency_s": None,
    }

    log.info("=" * 55)
    log.info("VOICE-FIRST PIPELINE START")
    try:
        transcript = transcribe(audio_bytes)
        result["transcript"] = transcript
        log.info("VOICE-FIRST TRANSCRIBE ✅ %r", transcript[:80])
    except Exception as exc:
        result["error"] = f"Speech-to-text failed: {exc}"
        log.error("VOICE-FIRST TRANSCRIBE ❌ %s", exc)
        return result

    answer_result = answer_query_as_audio(transcript)
    result.update(answer_result)
    log.info("=" * 55)
    return result


def run_voice_rag(audio_bytes: bytes) -> dict:
    """
    Backward-compatible wrapper that preserves the legacy return shape.
    """
    result = run_voice_only_rag(audio_bytes)
    result.setdefault("transcript", "")
    result.setdefault("answer", "")
    return result
