"""
log_verifier.py — Verifies that all critical log events fired correctly.

How it works:
  1. Attaches an in-memory handler to the root logger before the pipeline runs.
  2. Captures every LogRecord emitted during execution.
  3. After the pipeline finishes, searches captured records for required
     key phrases that prove each major phase ran successfully.
  4. Prints a pass/fail report and raises AssertionError on any failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import ClassVar


# ── Capture handler ───────────────────────────────────────────────────────────

class _CaptureHandler(logging.Handler):
    """In-memory handler that stores every LogRecord emitted."""

    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self) -> list[str]:
        return [self.format(record) for record in self.records]

    def clear(self) -> None:
        self.records.clear()


# ── Required log signatures ───────────────────────────────────────────────────

@dataclass
class LogCheck:
    """A single log verification rule."""
    name:    str          # human-readable name for the report
    phrase:  str          # substring that must appear in at least one log message
    logger:  str = ""     # if set, only search logs from this logger name
    found:   bool = field(default=False, init=False)


REQUIRED_LOG_CHECKS: list[LogCheck] = [
    # ── Scraper ──────────────────────────────────────────────────────────────
    LogCheck("Scraper started",       "Starting crawl of",              "scraper"),
    LogCheck("Page fetched",          "PAGE [",                         "scraper"),
    LogCheck("Text extracted",        "chars extracted",                "scraper"),
    LogCheck("Links discovered",      "Discovered",                     "scraper"),
    LogCheck("Scraper complete",      "SCRAPER COMPLETE",               "scraper"),

    # ── Chunker ──────────────────────────────────────────────────────────────
    LogCheck("Chunker started",       "Splitting",                      "chunker"),
    LogCheck("Chunk created",         "Chunk [",                        "chunker"),
    LogCheck("Chunker complete",      "CHUNKER COMPLETE",               "chunker"),

    # ── Embedder ─────────────────────────────────────────────────────────────
    LogCheck("Embedder started",      "Generating embeddings",          "embedder"),
    LogCheck("Batch embedded",        "BATCH [",                        "embedder"),
    LogCheck("Individual embedded",   "Embedded chunk",                 "embedder"),
    LogCheck("Embedder complete",     "EMBEDDER COMPLETE",              "embedder"),

    # ── Vector Store ─────────────────────────────────────────────────────────
    LogCheck("DB connection OK",      "DB connection OK",               "vector_store"),
    LogCheck("Schema initialised",    "Schema ready",                   "vector_store"),
    LogCheck("Store started",         "Storing",                        "vector_store"),
    LogCheck("Row inserted",          "Batch [",                        "vector_store"),
    LogCheck("Store complete",        "VECTOR STORE COMPLETE",          "vector_store"),

    # ── Pipeline ─────────────────────────────────────────────────────────────
    LogCheck("Pipeline started",      "PIPELINE START",                 "pipeline"),
    LogCheck("Pipeline complete",     "PIPELINE COMPLETE",              "pipeline"),
]


# ── Verifier class ────────────────────────────────────────────────────────────

class LogVerifier:
    """
    Attach before the pipeline runs; call verify() after it finishes.

    Usage:
        verifier = LogVerifier()
        verifier.attach()
        run_pipeline()
        verifier.verify()
    """

    def __init__(self):
        self._handler = _CaptureHandler()
        self._handler.setFormatter(
            logging.Formatter("%(name)s | %(message)s")
        )
        self._attached = False

    def attach(self) -> None:
        """Start capturing all log records."""
        root = logging.getLogger()
        root.addHandler(self._handler)
        self._attached = True
        logging.getLogger("log_verifier").info(
            "LogVerifier attached — monitoring %d checks",
            len(REQUIRED_LOG_CHECKS),
        )

    def detach(self) -> None:
        """Stop capturing log records."""
        if self._attached:
            logging.getLogger().removeHandler(self._handler)
            self._attached = False

    def verify(self, strict: bool = False) -> bool:
        """
        Check each required log phrase against captured records.

        Args:
            strict: If True, raise AssertionError on any failure.

        Returns:
            True if all checks pass, False otherwise.
        """
        logger = logging.getLogger("log_verifier")
        all_messages = self._handler.messages()

        # For each check, search only the messages from its target logger
        for check in REQUIRED_LOG_CHECKS:
            for msg in all_messages:
                if check.logger and not msg.startswith(check.logger):
                    continue
                if check.phrase in msg:
                    check.found = True
                    break

        # ── Print verification report ─────────────────────────────────────
        passed = [c for c in REQUIRED_LOG_CHECKS if c.found]
        failed = [c for c in REQUIRED_LOG_CHECKS if not c.found]

        separator = "═" * 70
        print(f"\n{separator}")
        print("  🔍  LOG VERIFICATION REPORT")
        print(separator)
        print(f"  Total checks : {len(REQUIRED_LOG_CHECKS)}")
        print(f"  ✅  Passed   : {len(passed)}")
        print(f"  ❌  Failed   : {len(failed)}")
        print()

        # Passed checks
        if passed:
            print("  PASSED CHECKS:")
            for c in passed:
                scope = f"[{c.logger}]" if c.logger else "[any]"
                print(f"    ✅  {c.name:<35}  phrase='{c.phrase[:35]}'  {scope}")

        # Failed checks
        if failed:
            print("\n  FAILED CHECKS (log event not found):")
            for c in failed:
                scope = f"[{c.logger}]" if c.logger else "[any]"
                print(f"    ❌  {c.name:<35}  phrase='{c.phrase[:35]}'  {scope}")

        print(separator)

        all_pass = len(failed) == 0
        if all_pass:
            print("\n  🎉  ALL LOG CHECKS PASSED — logging is working correctly!")
            logger.info("LOG VERIFICATION — ALL %d checks PASSED ✅", len(REQUIRED_LOG_CHECKS))
        else:
            print(f"\n  ⚠️   {len(failed)} LOG CHECK(S) FAILED.")
            print("       Possible causes:")
            print("       • That pipeline phase encountered an error and was skipped.")
            print("       • The log phrase doesn't match what was actually emitted.")
            print("       • The logger name filter is too strict.")
            logger.warning(
                "LOG VERIFICATION — %d/%d checks FAILED",
                len(failed), len(REQUIRED_LOG_CHECKS),
            )
            if strict:
                raise AssertionError(
                    f"Log verification failed: {len(failed)} checks did not pass. "
                    f"Failed: {[c.name for c in failed]}"
                )

        print(separator + "\n")
        return all_pass

    def print_all_captured(self) -> None:
        """Dump every captured log message — useful for debugging."""
        print("\n" + "─" * 70)
        print("  ALL CAPTURED LOG MESSAGES:")
        print("─" * 70)
        for i, msg in enumerate(self._handler.messages(), 1):
            print(f"  [{i:04d}]  {msg}")
        print("─" * 70 + "\n")

    @property
    def total_captured(self) -> int:
        return len(self._handler.records)