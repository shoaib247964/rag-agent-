"""
chunker.py — Splits scraped page text into RAG-ready overlapping chunks.

Strategy:
  RecursiveCharacterTextSplitter tries to break at paragraph → sentence →
  word boundaries in order, preserving semantic coherence within each chunk.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LEN

logger = logging.getLogger("chunker")

_WS_RE = re.compile(r"\s+")


def _normalise_line(line: str) -> str:
    return _WS_RE.sub(" ", line).strip()


def _is_nav_like(line: str) -> bool:
    lowered = line.lower()
    if "vle login" in lowered:
        return True
    if "apply visit enquire" in lowered:
        return True
    if "work with us" in lowered:
        return True
    if "all rights reserved" in lowered:
        return True
    if "copyright" in lowered:
        return True
    if "disclaimer:" in lowered and len(line) < 240:
        return True
    if "sunmarke school is not responsible" in lowered:
        return True
    words = [w for w in re.findall(r"[a-zA-Z]+", line) if w]
    if len(words) >= 8:
        short = sum(1 for w in words if len(w) <= 7)
        if short / max(len(words), 1) >= 0.85:
            return True
    return False


def _clean_page_text(text: str, boilerplate_lines: set[str]) -> str:
    lines = []
    prev = None
    for raw in text.splitlines():
        line = _normalise_line(raw)
        if not line:
            continue
        if line == prev:
            continue
        prev = line
        if line in boilerplate_lines:
            continue
        if _is_nav_like(line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _detect_boilerplate_lines(pages: list[dict]) -> set[str]:
    if not pages:
        return set()
    counter: Counter[str] = Counter()
    pages_n = len(pages)
    for page in pages:
        raw = page.get("text") or ""
        unique_lines = {
            _normalise_line(ln)
            for ln in raw.splitlines()
            if _normalise_line(ln)
        }
        for ln in unique_lines:
            if 4 <= len(ln) <= 160:
                counter[ln] += 1

    threshold = max(4, int(pages_n * 0.25))
    boilerplate = {ln for ln, count in counter.items() if count >= threshold and _is_nav_like(ln)}
    return boilerplate


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split every scraped page into overlapping text chunks.

    Args:
        pages: List of {"url": str, "text": str, "char_count": int} dicts
               as returned by scraper.scrape_website().

    Returns:
        List of chunk dicts:
            {
                "chunk_id"   : str,   e.g. "https://…__chunk_003"
                "content"    : str,   the chunk text
                "source_url" : str,   originating page URL
                "chunk_index": int,   0-based index within the page
                "char_count" : int,   len(content)
            }
    """
    logger.info("=" * 60)
    logger.info("CHUNKER  — Splitting %d pages", len(pages))
    logger.info(
        "Settings — CHUNK_SIZE=%d  OVERLAP=%d  MIN_LEN=%d",
        CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LEN,
    )
    logger.info("=" * 60)

    print("\n" + "━" * 70)
    print("  ✂️   PHASE 2 — TEXT CHUNKING")
    print("━" * 70)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks: list[dict] = []
    skipped_total   = 0
    page_summary    = []
    boilerplate_lines = _detect_boilerplate_lines(pages)

    for page_idx, page in enumerate(pages):
        url     = page["url"]
        title = (page.get("title") or "").strip()
        raw_text = page.get("text") or ""
        text = _clean_page_text(raw_text, boilerplate_lines)
        if title and title.lower() not in text[:200].lower():
            text = f"{title}\n\n{text}".strip()

        logger.info(
            "──────────────────────────────────────────────────────"
        )
        logger.info(
            "Chunking page [%02d/%02d]: %s  (%d chars)",
            page_idx + 1, len(pages), url, len(text),
        )

        raw_splits = splitter.split_text(text)
        logger.info(
            "Raw splits produced by splitter: %d", len(raw_splits)
        )

        page_chunks = []
        skipped     = 0

        for idx, split_text in enumerate(raw_splits):
            stripped = split_text.strip()

            # Skip trivially short chunks (nav fragments, isolated headings)
            if len(stripped) < MIN_CHUNK_LEN:
                skipped += 1
                logger.debug(
                    "  SKIP chunk %d — too short (%d chars): %r",
                    idx, len(stripped), stripped[:60],
                )
                continue

            chunk_hash = hashlib.sha1(f"{url}\n{stripped}".encode("utf-8", errors="ignore")).hexdigest()
            chunk = {
                "chunk_id"   : f"{url}__{chunk_hash}",
                "content"    : stripped,
                "title"      : title,
                "content_hash": chunk_hash,
                "source_url" : url,
                "chunk_index": idx,
                "char_count" : len(stripped),
            }
            page_chunks.append(chunk)

            # ── Print every chunk ──────────────────────────────────────────
            print(f"\n  ┌{'─'*66}┐")
            print(f"  │ PAGE {page_idx+1:02d}  |  CHUNK {idx:04d}  |  {len(stripped):>5} chars")
            print(f"  │ SOURCE : {url[:65]}")
            print(f"  │ ID     : {chunk['chunk_id'][-55:]}")
            print(f"  ├{'─'*66}┤")
            # Print full chunk content, indented
            for line in stripped.splitlines():
                # Word-wrap long lines at 64 chars
                while len(line) > 64:
                    print(f"  │ {line[:64]}")
                    line = line[64:]
                print(f"  │ {line}")
            print(f"  └{'─'*66}┘")

            logger.info(
                "  ✅ Chunk [%04d]  chars=%d  id=%s",
                idx, len(stripped), chunk["chunk_id"][-50:],
            )

        skipped_total += skipped
        all_chunks.extend(page_chunks)
        page_summary.append((url, len(raw_splits), len(page_chunks), skipped))

        logger.info(
            "Page %02d done — kept %d chunks, skipped %d short fragments",
            page_idx + 1, len(page_chunks), skipped,
        )

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "━" * 70)
    print("  CHUNKING SUMMARY")
    print("━" * 70)
    print(f"  {'Page':<50} {'Raw':>5} {'Kept':>5} {'Skip':>5}")
    print(f"  {'─'*50} {'─'*5} {'─'*5} {'─'*5}")
    for url, raw, kept, skip in page_summary:
        short_url = url.replace(BASE_URL_PLACEHOLDER, "…").rstrip("/")[-48:]
        print(f"  {short_url:<50} {raw:>5} {kept:>5} {skip:>5}")

    print(f"\n  ✅  Total chunks kept    : {len(all_chunks)}")
    print(f"  ⏭️   Total chunks skipped : {skipped_total}")
    total_chars = sum(c["char_count"] for c in all_chunks)
    print(f"  📦  Total chars in chunks: {total_chars:,}")
    avg = total_chars // len(all_chunks) if all_chunks else 0
    print(f"  📐  Average chunk length : {avg} chars")
    print("━" * 70 + "\n")

    logger.info(
        "CHUNKER COMPLETE — %d chunks produced from %d pages "
        "(%d short fragments discarded)",
        len(all_chunks), len(pages), skipped_total,
    )

    return all_chunks


# Module-level placeholder so the summary table works without importing config again
BASE_URL_PLACEHOLDER = "https://www.sunmarke.com"
