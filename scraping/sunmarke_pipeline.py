"""
scraper.py — Selenium + BeautifulSoup web crawler for sunmarke.com

Strategy:
  1. Launch headless Chrome via Selenium (handles JS-rendered pages).
  2. After page load, hand the DOM to BeautifulSoup for text extraction.
  3. Discover internal links and add to the BFS queue.
  4. Fall back to requests + BS4 if Chrome is not available.
"""

from __future__ import annotations

import logging
import os
import time
from urllib.parse import urljoin, urlparse, urldefrag
from collections import deque

import requests
from bs4 import BeautifulSoup, Tag

try:
    from config import (
        BASE_URL, MAX_PAGES, REQUEST_DELAY,
        PAGE_LOAD_WAIT, REQUEST_TIMEOUT,
    )
except ModuleNotFoundError:
    BASE_URL = "https://www.sunmarke.com/"
    MAX_PAGES = 200
    REQUEST_DELAY = 0.8
    PAGE_LOAD_WAIT = 2.0
    REQUEST_TIMEOUT = 30

logger = logging.getLogger("scraper")

# Sections relevant to a school RAG system
RELEVANT_KEYWORDS = {
    "admission", "curriculum", "fee", "facility", "facilities",
    "about", "contact", "news", "event", "primary", "secondary",
    "sixth", "early", "year", "term", "uniform", "transport",
    "sport", "art", "music", "stem", "ib", "igcse", "gcse",
    "safeguarding", "wellbeing", "parent", "staff",
}

# Tags that always contain boilerplate — strip before text extraction
NOISE_TAGS = [
    "script", "style", "noscript", "nav", "footer", "header",
    "meta", "link", "aside", "iframe", "svg", "button", "form",
]


# ── Selenium driver factory ───────────────────────────────────────────────────

def _build_selenium_driver():
    """
    Build a headless Chrome WebDriver.
    Returns the driver or None if Chrome is not installed.
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service

        opts = Options()
        chrome_bin = os.getenv("CHROME_BIN", "").strip()
        if chrome_bin:
            opts.binary_location = chrome_bin
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--window-size=1920,1080")
        opts.add_argument(
            "--user-agent=Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
        )

        # Try webdriver-manager first (auto-downloads chromedriver)
        try:
            from webdriver_manager.chrome import ChromeDriverManager
            service = Service(ChromeDriverManager().install())
            driver = webdriver.Chrome(service=service, options=opts)
        except Exception:
            # Fall back to system chromedriver
            driver = webdriver.Chrome(options=opts)

        driver.set_page_load_timeout(PAGE_LOAD_WAIT + 10)
        logger.info("✅ Selenium Chrome driver initialised (headless mode)")
        return driver

    except Exception as exc:
        logger.warning(
            "⚠️  Selenium/Chrome not available (%s). "
            "Falling back to requests + BeautifulSoup.", exc
        )
        return None


# ── Single-page fetchers ──────────────────────────────────────────────────────

def _fetch_with_selenium(driver, url: str) -> str | None:
    """Fetch a page's HTML using Selenium (JS-rendered)."""
    try:
        driver.get(url)
        time.sleep(PAGE_LOAD_WAIT)          # wait for JS hydration
        return driver.page_source
    except Exception as exc:
        logger.error("Selenium fetch failed for %s — %s", url, exc)
        return None


def _fetch_with_requests(session: requests.Session, url: str) -> str | None:
    """Fetch a page's HTML using requests (static fallback)."""
    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        if "text/html" not in resp.headers.get("Content-Type", ""):
            logger.debug("Skipping non-HTML content at %s", url)
            return None
        return resp.text
    except requests.RequestException as exc:
        logger.error("requests fetch failed for %s — %s", url, exc)
        return None


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_text(html: str, url: str) -> str:
    """
    Parse HTML with BeautifulSoup and return clean visible text.
    Removes all noise tags (nav, footer, scripts) before extraction.
    """
    soup = BeautifulSoup(html, "lxml")

    # Strip noise tags in-place
    for tag in soup(NOISE_TAGS):
        tag.decompose()

    # Prefer semantic main content, fall back to body
    main: Tag | None = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="content")
        or soup.find(id="main")
        or soup.find(class_="content")
        or soup.body
    )
    if main is None:
        logger.warning("No body content found at %s", url)
        return ""

    raw_text = main.get_text(separator="\n", strip=True)

    # Collapse runs of blank lines
    lines    = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    cleaned  = "\n".join(lines)
    return cleaned


def _extract_title(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    if h1 is not None:
        h1_text = h1.get_text(separator=" ", strip=True)
        if h1_text:
            return h1_text
    if soup.title is not None:
        title_text = soup.title.get_text(separator=" ", strip=True)
        title_text = title_text.replace(" | ", " — ").strip()
        if title_text:
            return title_text
    return ""


# ── Link discovery ────────────────────────────────────────────────────────────

def _discover_links(html: str, current_url: str) -> list[str]:
    """Return all normalised internal links found on the page."""
    soup  = BeautifulSoup(html, "lxml")
    base  = urlparse(BASE_URL)
    links = []

    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = urljoin(current_url, href)
        defragged, _ = urldefrag(absolute)
        parsed = urlparse(defragged)
        # Keep only internal http/https links
        if parsed.scheme in ("http", "https") and parsed.netloc == base.netloc:
            # Normalise trailing slash
            norm = defragged.rstrip("/") + "/"
            links.append(norm)

    return list(dict.fromkeys(links))  # deduplicate, preserve order


# ── Main crawler ──────────────────────────────────────────────────────────────

def scrape_website() -> list[dict]:
    """
    Crawl sunmarke.com breadth-first using Selenium → requests fallback.

    Returns:
        List of {"url": str, "text": str, "char_count": int} records,
        one per successfully scraped page.
    """
    logger.info("=" * 60)
    logger.info("SCRAPER  — Starting crawl of %s", BASE_URL)
    logger.info("Settings — MAX_PAGES=%d  DELAY=%.1fs", MAX_PAGES, REQUEST_DELAY)
    logger.info("=" * 60)

    driver  = _build_selenium_driver()
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
        )
    })

    visited: set[str]  = set()
    queue:   deque[str] = deque([BASE_URL.rstrip("/") + "/"])
    pages:   list[dict] = []

    print("\n" + "━" * 70)
    print("  🌐  PHASE 1 — WEB SCRAPING")
    print("━" * 70)

    try:
        while queue and len(visited) < MAX_PAGES:
            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)

            page_num = len(visited)
            logger.info("──────────────────────────────────────────────────────")
            logger.info("PAGE [%03d/%03d]  Fetching → %s", page_num, MAX_PAGES, url)

            # Fetch HTML
            html: str | None = None
            if driver:
                html = _fetch_with_selenium(driver, url)
            if html is None:
                html = _fetch_with_requests(session, url)

            if html is None:
                logger.warning("SKIP — could not fetch %s", url)
                continue

            # Extract text
            title = _extract_title(html)
            text = _extract_text(html, url)
            char_count = len(text)

            if char_count < 150:
                logger.warning(
                    "SKIP — too little content (%d chars) at %s", char_count, url
                )
                continue

            pages.append({"url": url, "title": title, "text": text, "char_count": char_count})

            # ── Print scraped text preview ──────────────────────────────────
            print(f"\n{'─'*70}")
            print(f"  📄  PAGE {page_num:03d}: {url}")
            print(f"  📊  Characters extracted: {char_count:,}")
            print(f"{'─'*70}")
            print("  RAW SCRAPED TEXT (first 800 chars):")
            print()
            preview = text[:800].replace("\n", "\n  ")
            print(f"  {preview}")
            if len(text) > 800:
                print(f"\n  ... [{char_count - 800:,} more characters] ...")
            print()

            logger.info(
                "✅ Scraped %s — %d chars extracted, total pages so far: %d",
                url, char_count, len(pages),
            )

            # Discover and enqueue new links
            new_links = _discover_links(html, url)
            added = 0
            for link in new_links:
                if link not in visited and link not in queue:
                    lower = link.lower()
                    if any(k in lower for k in RELEVANT_KEYWORDS):
                        queue.appendleft(link)
                    else:
                        queue.append(link)
                    added += 1

            logger.info(
                "🔗 Discovered %d new links on this page (queue size: %d)",
                added, len(queue),
            )

            time.sleep(REQUEST_DELAY)

    finally:
        if driver:
            driver.quit()
            logger.info("Selenium driver closed.")

    print("\n" + "━" * 70)
    logger.info("SCRAPER COMPLETE — %d pages scraped out of %d visited",
                len(pages), len(visited))
    print(f"  ✅  Total pages successfully scraped : {len(pages)}")
    print(f"  📋  Total pages visited              : {len(visited)}")
    print(f"  📦  Total characters collected       : {sum(p['char_count'] for p in pages):,}")
    print("━" * 70 + "\n")

    return pages
