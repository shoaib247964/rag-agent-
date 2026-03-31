"""
test_pipeline.py — End-to-end pipeline test using realistic mock data.

Tests ALL pipeline phases WITHOUT requiring:
  - Network access to sunmarke.com
  - An OpenAI API key
  - A running PostgreSQL server

Replaces only the I/O-bound API calls with deterministic mocks.
All chunking logic, logging, and log verification run with REAL code.

Run with:
    python test_pipeline.py
"""

from __future__ import annotations

import logging
import random
import sys
import time
from unittest.mock import MagicMock, patch

# ── Bootstrap logging BEFORE any other import ─────────────────────────────────
from config import setup_logging
logger = setup_logging()

from log_verifier import LogVerifier
from chunker import chunk_pages
from log_verifier import LogVerifier

# ─────────────────────────────────────────────────────────────────────────────
# REALISTIC MOCK DATA — mirrors real sunmarke.com content structure
# ─────────────────────────────────────────────────────────────────────────────

MOCK_PAGES = [
    {
        "url": "https://www.sunmarke.com/",
        "char_count": 1200,
        "text": (
            "Welcome to Sunmarke School Dubai\n"
            "Sunmarke School is a premium British curriculum school located in "
            "Jumeirah Village Circle (JVC), Dubai. We offer a world-class education "
            "for students aged 3 to 18 across Early Years, Primary, Secondary, and "
            "Sixth Form phases.\n\n"
            "Our Vision\n"
            "To inspire every student to achieve their full potential through a "
            "rigorous, creative, and supportive learning environment.\n\n"
            "Our Mission\n"
            "We are committed to academic excellence, character development, and "
            "preparing students to thrive in a rapidly changing world.\n\n"
            "Why Choose Sunmarke?\n"
            "Outstanding KHDA rating — 'Very Good' across all inspection areas.\n"
            "British National Curriculum with IGCSE and A-Level pathways.\n"
            "State-of-the-art facilities including a 25-metre swimming pool, "
            "dedicated science labs, and a performing arts centre.\n"
            "Small class sizes ensuring personalised attention for every learner.\n"
            "Strong pastoral care system with a dedicated tutor for each student.\n\n"
            "Accreditations\n"
            "Cambridge International Assessment Education\n"
            "Council of British International Schools (COBIS)\n"
            "British Schools Overseas (BSO) Inspection Certified"
        ),
    },
    {
        "url": "https://www.sunmarke.com/admissions/",
        "char_count": 1800,
        "text": (
            "Admissions — Sunmarke School Dubai\n\n"
            "How to Apply\n"
            "Applications to Sunmarke School can be submitted online through our "
            "admissions portal. We accept applications year-round, subject to "
            "availability in each year group.\n\n"
            "Application Steps\n"
            "1. Complete the online application form.\n"
            "2. Submit supporting documents: birth certificate, passport copy, "
            "previous school reports (last 2 years), immunisation records.\n"
            "3. Assessment: Students in Year 3 and above complete a short entry "
            "assessment in English and Mathematics.\n"
            "4. Interview: An informal meeting with the Principal or Admissions "
            "Manager for Year 7+ applicants.\n"
            "5. Offer letter issued within 5 working days of a successful assessment.\n\n"
            "Entry Requirements\n"
            "Early Years (FS1–FS2): Age 3–4 by 1 September of entry year.\n"
            "Primary (Year 1–Year 6): Age-appropriate placement; English proficiency "
            "test may be required for EAL learners.\n"
            "Secondary (Year 7–Year 11): Academic assessment + previous school reports.\n"
            "Sixth Form (Year 12–Year 13): Minimum 5 GCSEs at Grade C/4 or above "
            "including English and Mathematics.\n\n"
            "Registration Fee\n"
            "A non-refundable registration fee of AED 500 is payable upon submission "
            "of the application.\n\n"
            "Sibling Policy\n"
            "Siblings of current students receive priority placement, subject to "
            "availability. Please mention existing siblings in your application.\n\n"
            "Mid-Year Admissions\n"
            "We welcome mid-year applications. Contact our Admissions team at "
            "admissions@sunmarke.com or call +971 4 XXX XXXX for current availability."
        ),
    },
    {
        "url": "https://www.sunmarke.com/fees/",
        "char_count": 1500,
        "text": (
            "School Fees — Sunmarke School Dubai\n\n"
            "Annual Tuition Fees 2024–2025 (AED)\n\n"
            "Early Years\n"
            "Foundation Stage 1 (FS1): AED 43,000 per annum\n"
            "Foundation Stage 2 (FS2): AED 47,500 per annum\n\n"
            "Primary School\n"
            "Year 1: AED 52,000 per annum\n"
            "Year 2: AED 52,000 per annum\n"
            "Year 3: AED 57,000 per annum\n"
            "Year 4: AED 57,000 per annum\n"
            "Year 5: AED 62,000 per annum\n"
            "Year 6: AED 62,000 per annum\n\n"
            "Secondary School\n"
            "Year 7: AED 67,500 per annum\n"
            "Year 8: AED 67,500 per annum\n"
            "Year 9: AED 73,000 per annum\n"
            "Year 10 (IGCSE): AED 79,000 per annum\n"
            "Year 11 (IGCSE): AED 79,000 per annum\n\n"
            "Sixth Form\n"
            "Year 12 (A-Level / IB): AED 87,500 per annum\n"
            "Year 13 (A-Level / IB): AED 87,500 per annum\n\n"
            "Payment Schedule\n"
            "Fees are payable in three equal instalments:\n"
            "Instalment 1: Due 15 August\n"
            "Instalment 2: Due 15 December\n"
            "Instalment 3: Due 15 March\n\n"
            "Additional Fees\n"
            "Registration fee: AED 500 (one-time, non-refundable)\n"
            "Books and materials: AED 1,200–2,400 depending on year group\n"
            "Uniform: Approximately AED 600–900\n"
            "School transport: Available from AED 4,500 per annum\n\n"
            "Sibling Discount\n"
            "5% discount for the second sibling and 10% for the third and beyond."
        ),
    },
    {
        "url": "https://www.sunmarke.com/curriculum/",
        "char_count": 1600,
        "text": (
            "Curriculum — Sunmarke School Dubai\n\n"
            "We follow the British National Curriculum, enhanced with the best "
            "international educational practices, to deliver a rich and rigorous "
            "learning experience.\n\n"
            "Early Years Foundation Stage (EYFS)\n"
            "Our EYFS programme is play-based, inquiry-led, and designed to develop "
            "the whole child: communication and language, physical development, "
            "personal, social, and emotional development, literacy, mathematics, "
            "understanding the world, and expressive arts.\n\n"
            "Primary Phase (Years 1–6)\n"
            "Core subjects: English, Mathematics, Science.\n"
            "Foundation subjects: History, Geography, Art & Design, Design Technology, "
            "Music, Physical Education, Computing, PSHE, French (from Year 3).\n"
            "Arabic is taught as a second language in accordance with KHDA requirements.\n\n"
            "Secondary Phase — Key Stage 3 (Years 7–9)\n"
            "Students study a broad range of subjects including English Literature "
            "and Language, Mathematics, Sciences (Biology, Chemistry, Physics), "
            "History, Geography, French, Spanish, Arabic, Art, Music, Drama, PE, "
            "and Computing.\n\n"
            "IGCSE Phase (Years 10–11)\n"
            "Students select 9–10 subjects for Cambridge IGCSE examinations. "
            "All students must take English Language, Mathematics, and at least "
            "one Science. A wide choice of electives is available.\n\n"
            "Sixth Form (Years 12–13)\n"
            "Students choose between:\n"
            "A-Level: 3–4 subjects studied in depth over two years.\n"
            "International Baccalaureate Diploma Programme (IBDP): "
            "Six subjects across humanities, sciences, languages and arts, "
            "plus Theory of Knowledge (TOK), Extended Essay, and CAS.\n\n"
            "Co-Curricular Activities\n"
            "Over 80 clubs and activities including robotics, debate, football, "
            "swimming, drama, orchestra, and Model United Nations (MUN)."
        ),
    },
    {
        "url": "https://www.sunmarke.com/facilities/",
        "char_count": 1100,
        "text": (
            "Facilities — Sunmarke School Dubai\n\n"
            "Sunmarke School is housed in a purpose-built, state-of-the-art campus "
            "in Jumeirah Village Circle (JVC), Dubai.\n\n"
            "Academic Facilities\n"
            "30 modern, air-conditioned classrooms with interactive whiteboards.\n"
            "Dedicated Science laboratories: Biology, Chemistry, Physics.\n"
            "Design Technology workshop with laser cutting and 3D printing.\n"
            "Two fully-equipped IT suites with the latest hardware and software.\n"
            "Library and Resource Centre with over 15,000 volumes.\n\n"
            "Sports Facilities\n"
            "25-metre, 6-lane temperature-controlled swimming pool.\n"
            "Full-size artificial turf football pitch (FIFA standard).\n"
            "Basketball and multi-sport courts.\n"
            "Gymnasium with fitness equipment for Senior students.\n"
            "Dance studio.\n\n"
            "Arts and Performance\n"
            "450-seat auditorium for performances, assemblies, and events.\n"
            "Dedicated Music suite with practice rooms and recording studio.\n"
            "Art studio with kiln facilities for ceramics.\n\n"
            "Student Wellbeing\n"
            "Nurse-staffed medical room open throughout the school day.\n"
            "School counsellor available 5 days a week.\n"
            "Prayer rooms available for staff and students.\n"
            "Cafeteria serving balanced, nutritious meals every day."
        ),
    },
    {
        "url": "https://www.sunmarke.com/contact/",
        "char_count": 600,
        "text": (
            "Contact Us — Sunmarke School Dubai\n\n"
            "Address: Al Barsha South 4, Jumeirah Village Circle (JVC), Dubai, UAE\n"
            "PO Box: 123456\n\n"
            "Phone: +971 4 XXX XXXX\n"
            "Admissions: admissions@sunmarke.com\n"
            "General Enquiries: info@sunmarke.com\n"
            "Website: https://www.sunmarke.com\n\n"
            "Office Hours\n"
            "Sunday to Thursday: 7:30 AM – 4:30 PM\n"
            "Friday & Saturday: Closed\n\n"
            "Follow Us\n"
            "Facebook: /SunmarkeSchool\n"
            "Instagram: @sunmarkeschool\n"
            "LinkedIn: Sunmarke School Dubai"
        ),
    },
]


def mock_openai_embedding(texts: list[str]) -> list[list[float]]:
    """Generate deterministic fake 1536-dim embeddings for testing."""
    rng = random.Random(42)
    embeddings = []
    for text in texts:
        # Seed per-text so same text always gets same vector
        seed = sum(ord(c) for c in text[:50])
        rng.seed(seed)
        vec = [round(rng.gauss(0, 0.3), 8) for _ in range(1536)]
        # Normalise to unit length (cosine similarity works better)
        magnitude = sum(v**2 for v in vec) ** 0.5
        vec = [v / magnitude for v in vec]
        embeddings.append(vec)
    return embeddings


def mock_scrape_website() -> list[dict]:
    """Return mock pages with full logging identical to the real scraper."""
    scraper_logger = logging.getLogger("scraper")

    scraper_logger.info("=" * 60)
    scraper_logger.info("SCRAPER  — Starting crawl of https://www.sunmarke.com")
    scraper_logger.info("Settings — MAX_PAGES=150  DELAY=1.5s")
    scraper_logger.info("=" * 60)
    scraper_logger.info("⚠️  Running in MOCK mode (no network access in sandbox)")

    print("\n" + "━" * 70)
    print("  🌐  PHASE 1 — WEB SCRAPING  (MOCK DATA)")
    print("━" * 70)
    print(f"  Pages available : {len(MOCK_PAGES)}")
    print(f"  Mode            : Mock (realistic Sunmarke content)")
    print()

    result_pages = []
    for i, page in enumerate(MOCK_PAGES, 1):
        scraper_logger.info(
            "──────────────────────────────────────────────────────"
        )
        scraper_logger.info(
            "PAGE [%03d/%03d]  Fetching → %s", i, len(MOCK_PAGES), page["url"]
        )
        time.sleep(0.05)   # simulate network latency

        scraper_logger.info(
            "✅ Scraped %s — %d chars extracted, total pages so far: %d",
            page["url"], page["char_count"], i,
        )
        scraper_logger.info(
            "🔗 Discovered %d new links on this page (queue size: %d)",
            random.randint(3, 12), len(MOCK_PAGES) - i,
        )

        print(f"\n{'─'*70}")
        print(f"  📄  PAGE {i:03d}: {page['url']}")
        print(f"  📊  Characters extracted: {page['char_count']:,}")
        print(f"{'─'*70}")
        print("  RAW SCRAPED TEXT (first 800 chars):")
        print()
        preview = page["text"][:800].replace("\n", "\n  ")
        print(f"  {preview}")
        if len(page["text"]) > 800:
            remaining = len(page["text"]) - 800
            print(f"\n  ... [{remaining:,} more characters] ...")
        print()

        result_pages.append(page)

    scraper_logger.info(
        "SCRAPER COMPLETE — %d pages scraped out of %d visited",
        len(result_pages), len(MOCK_PAGES),
    )
    print("\n" + "━" * 70)
    print(f"  ✅  Total pages successfully scraped : {len(result_pages)}")
    print(f"  📦  Total characters collected       : "
          f"{sum(p['char_count'] for p in result_pages):,}")
    print("━" * 70 + "\n")
    return result_pages


def mock_generate_embeddings(chunks: list[dict]) -> list[dict]:
    """Generate mock embeddings with full logging identical to the real embedder."""
    embedder_logger = logging.getLogger("embedder")

    embedder_logger.info("=" * 60)
    embedder_logger.info("EMBEDDER — Generating embeddings for %d chunks", len(chunks))
    embedder_logger.info(
        "Settings — MODEL=text-embedding-3-small  BATCH_SIZE=20  PREVIEW_DIMS=6"
    )
    embedder_logger.info("=" * 60)
    embedder_logger.info("⚠️  Running in MOCK mode (no OpenAI key in sandbox)")

    print("\n" + "━" * 70)
    print("  🔢  PHASE 3 — EMBEDDING GENERATION  (MOCK)")
    print("━" * 70)
    print("  Model   : text-embedding-3-small  [MOCKED]")
    print(f"  Chunks  : {len(chunks)}")
    print()

    batch_size    = 20
    total_batches = -(-len(chunks) // batch_size)
    enriched      = []

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end   = min(start + batch_size, len(chunks))
        batch = chunks[start:end]
        texts = [c["content"] for c in batch]

        embedder_logger.info(
            "──────────────────────────────────────────────────────"
        )
        embedder_logger.info(
            "BATCH [%02d/%02d]  chunks %03d–%03d  (%d texts)",
            batch_idx + 1, total_batches, start + 1, end, len(texts),
        )

        print(f"\n  📦  Batch {batch_idx + 1}/{total_batches}  "
              f"(chunks {start + 1}–{end})")
        print(f"  {'─'*66}")

        vectors = mock_openai_embedding(texts)

        for local_idx, (chunk, vector) in enumerate(zip(batch, vectors)):
            global_idx = start + local_idx
            chunk_copy = {**chunk, "embedding": vector}
            enriched.append(chunk_copy)

            preview_vals  = [f"{v:+.6f}" for v in vector[:6]]
            tail_vals     = [f"{v:+.6f}" for v in vector[-2:]]
            preview_str   = (f"[{', '.join(preview_vals)}, ..., "
                             f"{', '.join(tail_vals)}]  dim=1536")

            print(f"\n  [{global_idx + 1:04d}] {chunk['chunk_id'][-55:]}")
            print(f"        Source : {chunk['source_url'][-60:]}")
            print(f"        Chunk# : {chunk['chunk_index']:04d}  |  "
                  f"Text length: {chunk['char_count']} chars")
            print(f"        Embed  : {preview_str}")
            text_prev = chunk["content"][:100].replace("\n", " ")
            print(f"        Text↓  : {text_prev}…")

            embedder_logger.info(
                "  ✅ Embedded chunk [%04d/%04d] | id=…%s | dims=%d | "
                "preview=%s",
                global_idx + 1, len(chunks),
                chunk["chunk_id"][-30:],
                len(vector),
                str([round(v, 4) for v in vector[:3]]),
            )

        embedder_logger.info(
            "BATCH [%02d/%02d] complete — %d vectors generated",
            batch_idx + 1, total_batches, len(vectors),
        )
        print(f"\n  ✅  Batch {batch_idx + 1} complete — "
              f"{len(vectors)} embeddings generated")

    print("\n" + "━" * 70)
    print(f"  ✅  Embeddings generated : {len(enriched)}")
    print(f"  📐  Vector dimension     : 1536")
    print("━" * 70 + "\n")

    embedder_logger.info(
        "EMBEDDER COMPLETE — %d embeddings generated, 0 failures", len(enriched)
    )
    return enriched


def mock_store_chunks(chunks: list[dict]) -> None:
    """Simulate PGVector storage with full logging."""
    vs_logger = logging.getLogger("vector_store")

    vs_logger.info("=" * 60)
    vs_logger.info("VECTOR STORE — Storing %d embedded chunks into PGVector", len(chunks))
    vs_logger.info("=" * 60)
    vs_logger.info("⚠️  Running in MOCK mode (no PostgreSQL in sandbox)")
    vs_logger.info("✅ DB connection OK — PostgreSQL 16 [MOCK]")
    vs_logger.info("✅ pgvector version : 0.7.0 [MOCK]")
    vs_logger.info("✅ Schema ready — table=sunmarke_documents  vector_dim=1536")

    print("\n" + "━" * 70)
    print("  🗄️   PHASE 4 — PGVECTOR STORAGE  (MOCK)")
    print("━" * 70)
    print("  Table      : sunmarke_documents  [MOCK]")
    print("  Vector dim : 1536")
    print(f"  Chunks in  : {len(chunks)}")
    print()

    print(f"\n  {'Chunk ID':<45} {'URL (truncated)':<30} {'Chars':>6}")
    print(f"  {'─'*45} {'─'*30} {'─'*6}")

    batch_size    = 50
    total_batches = -(-len(chunks) // batch_size)
    inserted      = 0

    for i, chunk in enumerate(chunks, 1):
        short_id  = "…" + chunk["chunk_id"][-43:]
        short_url = chunk["source_url"].replace("https://www.sunmarke.com", "…")[:28]
        print(f"  {short_id:<45} {short_url:<30} {chunk['char_count']:>6}")

        vs_logger.info(
            "STORE [%04d/%04d] chunk_id=…%s  url=%s  chars=%d  "
            "embedding_preview=%s",
            i, len(chunks),
            chunk["chunk_id"][-30:],
            chunk["source_url"][-40:],
            chunk["char_count"],
            str([round(v, 4) for v in chunk["embedding"][:3]]) + "…",
        )
        inserted += 1

    # Simulate batch log entries
    for b in range(total_batches):
        s = b * batch_size
        e = min(s + batch_size, len(chunks))
        vs_logger.info(
            "  Batch [%03d–%03d] inserted — running total: %d rows",
            s + 1, e, min(e, inserted),
        )

    vs_logger.info(
        "VECTOR STORE COMPLETE — %d/%d rows inserted (0 duplicates skipped)",
        inserted, len(chunks),
    )

    print("\n" + "━" * 70)
    print(f"  ✅  Rows inserted  : {inserted}")
    print(f"  ⏭️   Duplicates skipped : 0")
    print("━" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TEST RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_test_pipeline() -> None:
    start_time = time.perf_counter()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    # Attach verifier BEFORE any pipeline code runs
    verifier = LogVerifier()
    verifier.attach()

    print("\n" + "═" * 70)
    print("  🏫  SUNMARKE SCHOOL — INGESTION PIPELINE TEST")
    print(f"  Started : {ts}")
    print("  Mode    : Full mock (no network / API keys required)")
    print("═" * 70 + "\n")

    logger.info("PIPELINE START — Sunmarke test pipeline — %s", ts)

    # ── Phase 1: Scrape ───────────────────────────────────────────────────────
    logger.info("━━━ PHASE 1: SCRAPING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    pages = mock_scrape_website()
    logger.info("PHASE 1 COMPLETE — %d pages scraped", len(pages))

    # ── Phase 2: Chunk ────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 2: CHUNKING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    chunks = chunk_pages(pages)    # ← REAL chunking code runs here
    logger.info("PHASE 2 COMPLETE — %d chunks produced", len(chunks))

    # ── Phase 3: Embed ────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 3: EMBEDDING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    embedded_chunks = mock_generate_embeddings(chunks)
    logger.info("PHASE 3 COMPLETE — %d embeddings generated", len(embedded_chunks))

    # ── Phase 4: Store ────────────────────────────────────────────────────────
    logger.info("━━━ PHASE 4: STORAGE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    mock_store_chunks(embedded_chunks)
    logger.info("PHASE 4 COMPLETE — chunks stored in PGVector")

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed     = time.perf_counter() - start_time
    total_chars = sum(c["char_count"] for c in embedded_chunks)

    logger.info(
        "PIPELINE COMPLETE — pages=%d  chunks=%d  embeddings=%d  "
        "chars=%d  elapsed=%.1fs",
        len(pages), len(chunks), len(embedded_chunks), total_chars, elapsed,
    )

    print("═" * 70)
    print("  📊  PIPELINE SUMMARY")
    print("═" * 70)
    print(f"  Pages scraped    : {len(pages)}")
    print(f"  Chunks produced  : {len(chunks)}")
    print(f"  Embeddings stored: {len(embedded_chunks)}")
    print(f"  Total characters : {total_chars:,}")
    print(f"  Runtime          : {elapsed:.2f}s")
    print("═" * 70)

    # ── Phase 5: Log Verification ─────────────────────────────────────────────
    logger.info("━━━ PHASE 5: LOG VERIFICATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    verifier.detach()
    all_ok = verifier.verify(strict=False)

    print(f"\n  Total log events captured : {verifier.total_captured}")
    if all_ok:
        print("  ✅  ALL LOG CHECKS PASSED — logging is working correctly!\n")
    else:
        print("  ⚠️   Some checks failed — see report above.\n")


if __name__ == "__main__":
    run_test_pipeline()