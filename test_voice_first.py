import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "RAG piplines"))

import rag
import app as app_entry

ui = app_entry.module


class VoiceOnlyRenderTests(unittest.TestCase):
    def test_render_response_result_shows_answer_text_and_audio(self):
        result = {
            "audio": None,
            "audio_segments": [{"id": "1", "mime": "audio/mp3", "b64": "ZmFrZQ=="}],
            "timestamp": "12:00:00",
            "chunks_found": 3,
            "latency_s": 0.21,
            "error": None,
            "transcript": "What is the IGCSE curriculum?",
            "answer": "Here is the visible answer text.",
            "sources": ["https://example.com/curriculum"],
            "in_scope": True,
        }

        with patch.object(ui.st, "markdown") as markdown:
            ui._render_query_bubble(result["transcript"])
            ui._render_response_result(result, player_id="test-player")

        rendered = " ".join(
            call.args[0]
            for call in markdown.call_args_list
            if call.args and isinstance(call.args[0], str)
        )

        self.assertIn(result["transcript"], rendered)
        self.assertIn(result["answer"], rendered)


class VoiceFirstLatencyTests(unittest.TestCase):
    def test_stream_answer_query_emits_incremental_text(self):
        def fake_embed(_: str) -> list[float]:
            return [0.1, 0.2, 0.3]

        def fake_retrieve(_: list[float], __: str) -> list[dict]:
            return [{
                "content": "Admissions info",
                "source_url": "https://example.com",
                "score": 0.91,
                "vector_score": 0.91,
                "lexical_score": 0.4,
            }]

        chunks = [
            type("Chunk", (), {
                "choices": [type("Choice", (), {
                    "delta": type("Delta", (), {"content": "Admissions are "})()
                })()]
            })(),
            type("Chunk", (), {
                "choices": [type("Choice", (), {
                    "delta": type("Delta", (), {"content": "open year-round."})()
                })()]
            })(),
        ]

        partials = []
        with patch.object(rag, "_embed", side_effect=fake_embed), \
             patch.object(rag, "_retrieve", side_effect=fake_retrieve), \
             patch.object(rag, "_openai") as openai_factory:
            openai_factory.return_value.chat.completions.create.return_value = chunks
            result = rag.stream_answer_query("How do I apply?", on_delta=partials.append)

        self.assertEqual(partials, ["Admissions are ", "Admissions are open year-round."])
        self.assertEqual(result["answer"], "Admissions are open year-round.")
        self.assertEqual(result["sources"], ["https://example.com"])
        self.assertIsNotNone(result["text_latency_s"])

    def test_answer_query_as_audio_stays_under_half_second_with_fast_dependencies(self):
        def fake_synthesize(_: str, max_chars: int = 2000) -> bytes:
            time.sleep(0.06)
            return b"audio-bytes"

        streamed_result = {
            "answer": "Admissions are open year-round.",
            "audio": None,
            "sources": ["https://example.com"],
            "in_scope": True,
            "chunks_found": 1,
            "error": None,
            "latency_s": 0.12,
            "text_latency_s": 0.12,
            "audio_latency_s": None,
        }

        with patch.object(rag, "stream_answer_query", return_value=streamed_result.copy()), \
             patch.object(rag, "synthesize", side_effect=fake_synthesize):
            result = rag.answer_query_as_audio("How do I apply?")

        self.assertIsNone(result["error"])
        self.assertEqual(result["audio"], b"audio-bytes")
        self.assertLess(result["latency_s"], 0.5)

    def test_stream_answer_and_audio_emits_audio_before_stream_end(self):
        def fake_embed(_: str) -> list[float]:
            return [0.1, 0.2, 0.3]

        def fake_retrieve(_: list[float], __: str) -> list[dict]:
            return [{
                "content": "Admissions info",
                "source_url": "https://example.com",
                "score": 0.91,
                "vector_score": 0.91,
                "lexical_score": 0.4,
                "keyword_score": 0.2,
            }]

        chunks = [
            type("Chunk", (), {
                "choices": [type("Choice", (), {
                    "delta": type("Delta", (), {"content": "Hello world. "})()
                })()]
            })(),
            type("Chunk", (), {
                "choices": [type("Choice", (), {
                    "delta": type("Delta", (), {"content": "Still typing"})()
                })()]
            })(),
        ]

        audio_calls = []

        with patch.object(rag, "_embed", side_effect=fake_embed), \
             patch.object(rag, "_retrieve", side_effect=fake_retrieve), \
             patch.object(rag, "_openai") as openai_factory, \
             patch.object(rag, "synthesize", return_value=b"audio-bytes"):
            openai_factory.return_value.chat.completions.create.return_value = chunks
            rag.stream_answer_and_audio(
                "hi",
                on_text_delta=lambda _: None,
                on_audio_chunk=lambda b, i: audio_calls.append((i, b)),
                tts_min_chars=1,
                tts_max_chars=50,
            )

        self.assertGreaterEqual(len(audio_calls), 1)


class RagRetrievalFallbackTests(unittest.TestCase):
    def test_query_terms_expand_school_specific_synonyms(self):
        terms = rag._query_terms("What is the IGCSE curriculum for admissions?")
        self.assertIn("igcse", terms)
        self.assertIn("year 10", terms)
        self.assertIn("curriculum", terms)
        self.assertIn("admissions", terms)
        self.assertIn("apply", terms)

    def test_generate_uses_keyword_supported_chunks(self):
        chunks = [{
            "content": "Students in Year 10 and Year 11 can choose IGCSE pathways.",
            "source_url": "https://example.com/curriculum",
            "score": 0.03,
            "vector_score": 0.0,
            "lexical_score": 0.0,
            "keyword_score": 0.8,
        }]

        with patch.object(rag, "_openai") as openai_factory:
            completion = type("Response", (), {
                "choices": [type("Choice", (), {
                    "message": type("Message", (), {"content": "Sunmarke offers IGCSE pathways in Year 10 and 11."})()
                })()],
                "usage": type("Usage", (), {"total_tokens": 42})(),
            })()
            openai_factory.return_value.chat.completions.create.return_value = completion

            answer, sources = rag._generate("What is the IGCSE curriculum?", chunks)

        self.assertIn("IGCSE", answer)
        self.assertEqual(sources, ["https://example.com/curriculum"])


if __name__ == "__main__":
    unittest.main()
