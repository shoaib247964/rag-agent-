"""
app.py — Streamlit Voice Agent UI for Sunmarke School Assistant.

Run:
    streamlit run app.py

Features:
  • Real-time mic recording (audio_recorder_streamlit — no file upload)
  • Whisper-1 Speech-to-Text
  • RAG pipeline against ingested Sunmarke content (PGVector)
  • GPT-4o grounded answer generation
  • ElevenLabs Turbo v2 Text-to-Speech with inline audio player
  • Full conversation history with expandable Q&A cards
  • Graceful error handling at every step
"""

from __future__ import annotations

import base64
import html
import json
import time
from datetime import datetime
from pathlib import Path
import sys

import streamlit as st
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "RAG piplines"))

import rag  # ← our backend (rag.py in same folder)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Sunmarke School Assistant",
    page_icon   = "🏫",
    layout      = "centered",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Header ── */
.hero-title {
    font-size: 2.1rem; font-weight: 700; color: #1a1a2e;
    margin-bottom: 0; line-height: 1.2;
}
.hero-sub {
    font-size: 1rem; color: #666; margin-top: 4px; margin-bottom: 1.5rem;
}

/* ── Query bubble ── */
.query-card {
    background: linear-gradient(135deg, #4361ee15, #3a0ca315);
    border: 1px solid #4361ee40;
    border-left: 4px solid #4361ee;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 1.2rem 0;
}
.query-label { font-size: 0.75rem; font-weight: 600;
               color: #4361ee; text-transform: uppercase;
               letter-spacing: 0.08em; margin-bottom: 4px; }
.query-text  { font-size: 1.05rem; color: #1a1a2e; font-weight: 500; }

/* ── Answer card ── */
.answer-card {
    background: #f8fff9;
    border: 1px solid #2dc65330;
    border-left: 4px solid #2dc653;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin: 1rem 0;
}
.answer-label { font-size: 0.75rem; font-weight: 600;
                color: #2dc653; text-transform: uppercase;
                letter-spacing: 0.08em; margin-bottom: 6px; }
.answer-text  { font-size: 1rem; color: #1a1a2e; line-height: 1.65; }

/* ── Out-of-scope card ── */
.oos-card {
    background: #fff8ed;
    border: 1px solid #f4a26140;
    border-left: 4px solid #f4a261;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
}

/* ── Error card ── */
.error-card {
    background: #fff5f5;
    border: 1px solid #e74c3c40;
    border-left: 4px solid #e74c3c;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
}

/* ── Source chips ── */
.source-chip {
    display: inline-block;
    background: #e8ecff;
    color: #4361ee;
    border: 1px solid #4361ee30;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    margin: 2px 3px;
    text-decoration: none;
}

/* ── Meta info row ── */
.meta-row {
    font-size: 0.78rem; color: #999; margin-top: 8px;
    display: flex; gap: 16px;
}

/* ── History entry ── */
.history-q { font-weight: 600; color: #4361ee; font-size: 0.92rem; }
.history-a { color: #333; font-size: 0.92rem; line-height: 1.6; }

/* ── Step status ── */
.step-row {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.9rem; color: #555; padding: 3px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults = {
        "history":        [],          # list of result dicts
        "last_audio_key": None,        # prevents re-processing same recording
        "total_queries":  0,
        "db_status":      None,        # (ok: bool, msg: str)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# HELPER RENDERERS
# ─────────────────────────────────────────────────────────────────────────────

def _audio_player_html(
    mp3_bytes: bytes,
    player_id: str = "player",
    autoplay: bool = True,
) -> str:
    b64 = base64.b64encode(mp3_bytes).decode()
    autoplay_attr = " autoplay" if autoplay else ""
    return (
        f'<audio id="{player_id}" controls{autoplay_attr} style="width:100%;margin-top:8px;">'
        f'<source src="data:audio/mp3;base64,{b64}" type="audio/mp3">'
        f"Your browser does not support the audio element.</audio>"
    )


def _history_entry_label(item: dict, index: int) -> str:
    ts = item.get("timestamp", "")
    mode = "🎙️" if item.get("mode") == "voice" else "⌨️"
    return f"{mode} Response {index} · {ts}"


def _public_history_item(result: dict) -> dict:
    return {
        "transcript": result.get("transcript", ""),
        "answer": result.get("answer", ""),
        "audio": result.get("audio"),
        "audio_segments": result.get("audio_segments", []),
        "sources": result.get("sources", []),
        "timestamp": result.get("timestamp", ""),
        "mode": result.get("mode", "voice"),
        "in_scope": result.get("in_scope", False),
        "chunks_found": result.get("chunks_found", 0),
        "latency_s": result.get("latency_s"),
        "error": result.get("error"),
    }


def _render_query_bubble(text: str) -> None:
    safe_text = html.escape(text).replace("\n", "<br>")
    st.markdown(
        f'<div class="query-card">'
        f'<div class="query-label">🎙️ Your Question</div>'
        f'<div class="query-text">{safe_text}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_response_result(result: dict, player_id: str = "player") -> None:
    answer = result.get("answer", "")
    audio = result.get("audio")
    audio_segments = result.get("audio_segments") or []
    sources = result.get("sources", [])
    in_scope = result.get("in_scope", False)
    error = result.get("error")
    if error and not answer and not audio:
        st.markdown(
            f'<div class="error-card">'
            f'<strong>❌ Voice Response Failed</strong><br>{error}'
            f"</div>",
            unsafe_allow_html=True,
        )
        return

    if answer:
        answer_title = "⚠️ Outside Knowledge Base" if not in_scope else "🏫 Answer"
        answer_class = "oos-card" if not in_scope else "answer-card"
        safe_answer = html.escape(answer).replace("\n", "<br>")
        st.markdown(
            f'<div class="{answer_class}">'
            f'<div class="answer-label">{answer_title}</div>'
            f'<div class="answer-text">{safe_answer}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if audio:
        st.markdown(_audio_player_html(audio, player_id=player_id), unsafe_allow_html=True)
    elif audio_segments:
        _render_streaming_audio(audio_segments, player_id=f"{player_id}-stream")

    if sources:
        chips = " ".join(
            f'<a href="{html.escape(source)}" target="_blank" class="source-chip">'
            f'{html.escape(source.replace("https://www.sunmarke.com", "sunmarke.com").rstrip("/"))}'
            f"</a>"
            for source in sources
        )
        st.markdown(
            f'<div style="margin-top:10px;">'
            f'<span style="font-size:0.78rem;color:#999;">📚 Sources: </span>'
            f"{chips}</div>",
            unsafe_allow_html=True,
        )

    chunks_n = result.get("chunks_found", 0)
    ts = result.get("timestamp", "")
    latency = result.get("latency_s")
    latency_text = f"{latency:.2f}s ready" if isinstance(latency, (float, int)) else "processing"
    st.markdown(
        f'<div class="meta-row">'
        f"<span>🔊 Voice-first response</span>"
        f"<span>📦 {chunks_n} chunks</span>"
        f"<span>⏱️ {latency_text}</span>"
        f"<span>🕐 {ts}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_streaming_audio(segments: list[dict], player_id: str) -> None:
    payload = {"player_id": player_id, "segments": segments}
    data_json = json.dumps(payload)
    html_doc = f"""
    <div id="{player_id}"></div>
    <script>
    (function() {{
      const payload = {data_json};
      const id = payload.player_id;
      const segs = payload.segments || [];

      window.__sunmarkeAudio = window.__sunmarkeAudio || {{}};
      const state = window.__sunmarkeAudio[id] || {{
        queue: [],
        seen: new Set(),
        playing: false,
        current: null,
        muted: false,
      }};
      window.__sunmarkeAudio[id] = state;

      for (const s of segs) {{
        if (!s || !s.id || !s.b64) continue;
        if (state.seen.has(s.id)) continue;
        state.seen.add(s.id);
        const mime = s.mime || "audio/mp3";
        const url = `data:${{mime}};base64,${{s.b64}}`;
        state.queue.push(url);
      }}

      function playNext() {{
        if (state.muted) {{
          state.playing = false;
          return;
        }}
        const next = state.queue.shift();
        if (!next) {{
          state.playing = false;
          return;
        }}
        state.playing = true;
        try {{
          const a = new Audio(next);
          state.current = a;
          a.onended = () => playNext();
          a.onerror = () => playNext();
          a.play().catch(() => playNext());
        }} catch (e) {{
          playNext();
        }}
      }}

      if (!state.playing) {{
        playNext();
      }}
    }})();
    </script>
    """
    components.html(html_doc, height=0)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🏫 Sunmarke Assistant")
        st.caption("Powered by OpenAI GPT-4o · Whisper · OpenAI TTS")
        st.divider()

        # ── DB Status ────────────────────────────────────────────────────
        st.markdown("**System Status**")
        if st.button("🔄 Check Connection", use_container_width=True):
            with st.spinner("Checking..."):
                st.session_state.db_status = rag.check_db()

        if st.session_state.db_status is not None:
            ok, msg = st.session_state.db_status
            if ok:
                st.success(msg, icon="✅")
            else:
                st.error(msg, icon="❌")
        else:
            st.info("Click above to test DB connection", icon="ℹ️")

        st.divider()

        # ── Stats ────────────────────────────────────────────────────────
        st.markdown("**Session Stats**")
        col1, col2 = st.columns(2)
        col1.metric("Queries", st.session_state.total_queries)
        col2.metric("In History", len(st.session_state.history))

        st.divider()

        # ── Tips ─────────────────────────────────────────────────────────
        st.markdown("**💡 Try asking:**")
        sample_qs = [
            "What are the school fees for Year 9?",
            "How do I apply for admissions?",
            "What sports facilities are available?",
            "What is the IGCSE curriculum?",
            "What are the office hours?",
        ]
        for q in sample_qs:
            st.caption(f"• {q}")

        st.divider()

        # ── Clear history ────────────────────────────────────────────────
        if st.session_state.history:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.history = []
                st.session_state.total_queries = 0
                st.rerun()

        st.caption("Answers are based solely on content from sunmarke.com")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _render_sidebar()

    # ── Hero header ───────────────────────────────────────────────────────────
    st.markdown(
        '<div class="hero-title">🏫 Sunmarke School Assistant</div>'
        '<div class="hero-sub">Ask about admissions, fees, curriculum, or facilities '
        '— by voice or by typing.</div>',
        unsafe_allow_html=True,
    )

    # ── Input tabs ────────────────────────────────────────────────────────────
    tab_voice, tab_text = st.tabs(["🎙️  Voice", "⌨️  Text"])

    audio_bytes: bytes | None = None
    text_query:  str   | None = None

    # ── Tab 1: Voice ──────────────────────────────────────────────────────────
    with tab_voice:
        st.markdown(
            "**Press the microphone → speak your question → press again to stop.**"
        )
        st.caption(
            "🔒 Your voice is sent directly to OpenAI Whisper for transcription "
            "and is not stored on our servers."
        )

        col_rec, col_help = st.columns([1, 2])
        with col_rec:
            audio_bytes = audio_recorder(
                text            = "",
                recording_color = "#e74c3c",
                neutral_color   = "#4361ee",
                icon_name       = "microphone",
                icon_size       = "3x",
                pause_threshold = 2.5,
                sample_rate     = 16_000,
            )

        with col_help:
            st.markdown(
                "🔴 **Red** = recording in progress  \n"
                "🔵 **Blue** = ready to record  \n\n"
                "Speak naturally — Whisper handles accents well."
            )

        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")
            st.caption(f"✅ Recording captured — {len(audio_bytes):,} bytes")

    # ── Tab 2: Text ───────────────────────────────────────────────────────────
    with tab_text:
        typed = st.text_area(
            "Type your question about Sunmarke School:",
            placeholder="e.g. What are the Year 10 IGCSE fees?",
            height=100,
            label_visibility="collapsed",
        )
        if st.button("🔍  Ask", type="primary", use_container_width=True):
            if typed.strip():
                text_query = typed.strip()
            else:
                st.warning("Please type a question first.")

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────
    # PROCESSING PIPELINE
    # ─────────────────────────────────────────────────────────────────────────

    trigger_audio = (
        audio_bytes is not None
        and len(audio_bytes) > 1000
        and id(audio_bytes) != st.session_state.last_audio_key
    )
    trigger_text  = text_query is not None

    if trigger_audio or trigger_text:
        # Mark this audio as processed so re-renders don't re-fire
        if trigger_audio:
            st.session_state.last_audio_key = id(audio_bytes)

        status_box = st.empty()
        query_box = st.empty()
        response_box = st.empty()

        def _status(step: str, done: bool = False, err: bool = False) -> None:
            icon = "✅" if done else ("❌" if err else "⏳")
            status_box.markdown(
                f'<div class="step-row">{icon} {step}</div>',
                unsafe_allow_html=True,
            )

        result: dict

        if trigger_text:
            result = {
                "transcript": text_query,
                "answer": "",
                "audio": None,
                "audio_segments": [],
                "sources": [],
                "in_scope": False,
                "chunks_found": 0,
                "error": None,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "mode": "text",
                "latency_s": None,
                "text_latency_s": None,
                "audio_latency_s": None,
            }
            with query_box.container():
                _render_query_bubble(text_query)
            _status("Streaming answer…")
            try:
                def _on_text_delta(partial_text: str) -> None:
                    result["answer"] = partial_text
                    with response_box.container():
                        _render_response_result(
                            result,
                            player_id=f"current-{st.session_state.total_queries + 1}",
                        )

                def _on_audio_chunk(audio_bytes: bytes, idx: int) -> None:
                    b64 = base64.b64encode(audio_bytes).decode()
                    result["audio_segments"].append({"id": f"{idx}", "mime": "audio/mp3", "b64": b64})
                    with response_box.container():
                        _render_response_result(
                            result,
                            player_id=f"current-{st.session_state.total_queries + 1}",
                        )

                answer_result = rag.stream_answer_and_audio(
                    text_query,
                    on_text_delta=_on_text_delta,
                    on_audio_chunk=_on_audio_chunk,
                )
                result.update(answer_result)
                with response_box.container():
                    _render_response_result(
                        result,
                        player_id=f"current-{st.session_state.total_queries + 1}",
                    )

                if result["error"] and not result["answer"]:
                    _status(f"Error: {result['error']}", err=True)
                else:
                    _status("Streaming + voice playing…", done=True)

            except Exception as exc:
                _status(f"Error: {exc}", err=True)
                result = {
                    "transcript": text_query,
                    "answer": "",
                    "audio": None,
                    "audio_segments": [],
                    "sources": [],
                    "in_scope": False,
                    "chunks_found": 0,
                    "error": str(exc),
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "mode": "text",
                    "latency_s": None,
                }
                with response_box.container():
                    _render_response_result(result, player_id=f"current-{st.session_state.total_queries + 1}")

        else:
            with st.spinner(""):
                _status("Transcribing your voice with Whisper…")
                result = {
                    "transcript": "",
                    "answer": "",
                    "audio": None,
                    "audio_segments": [],
                    "sources": [],
                    "in_scope": False,
                    "chunks_found": 0,
                    "error": None,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "mode": "voice",
                    "latency_s": None,
                    "text_latency_s": None,
                    "audio_latency_s": None,
                }
                try:
                    transcript = rag.transcribe(audio_bytes)
                    result["transcript"] = transcript
                    with query_box.container():
                        _render_query_bubble(transcript)

                    _status("Streaming answer…")

                    def _on_voice_delta(partial_text: str) -> None:
                        result["answer"] = partial_text
                        with response_box.container():
                            _render_response_result(
                                result,
                                player_id=f"current-{st.session_state.total_queries + 1}",
                            )

                    def _on_voice_audio_chunk(audio_bytes: bytes, idx: int) -> None:
                        b64 = base64.b64encode(audio_bytes).decode()
                        result["audio_segments"].append({"id": f"{idx}", "mime": "audio/mp3", "b64": b64})
                        with response_box.container():
                            _render_response_result(
                                result,
                                player_id=f"current-{st.session_state.total_queries + 1}",
                            )

                    answer_result = rag.stream_answer_and_audio(
                        transcript,
                        on_text_delta=_on_voice_delta,
                        on_audio_chunk=_on_voice_audio_chunk,
                    )
                    result.update(answer_result)
                    with response_box.container():
                        _render_response_result(
                            result,
                            player_id=f"current-{st.session_state.total_queries + 1}",
                        )

                    if result["error"] and not result["answer"]:
                        _status(f"Pipeline error: {result['error']}", err=True)
                    else:
                        _status("Streaming + voice playing…", done=True)
                except Exception as exc:
                    result["error"] = str(exc)
                    with response_box.container():
                        _render_response_result(
                            result,
                            player_id=f"current-{st.session_state.total_queries + 1}",
                        )
                    _status(f"Pipeline error: {exc}", err=True)

        status_box.empty()   # clear spinner text

        st.session_state.history.append(_public_history_item(result))
        st.session_state.total_queries += 1

    # ─────────────────────────────────────────────────────────────────────────
    # CONVERSATION HISTORY
    # ─────────────────────────────────────────────────────────────────────────

    if st.session_state.history:
        st.divider()
        st.markdown(
            f"### 📋 Conversation History  "
            f"<span style='font-size:0.85rem;color:#999;font-weight:400;'>"
            f"({len(st.session_state.history)} voice responses this session)</span>",
            unsafe_allow_html=True,
        )

        for i, item in enumerate(reversed(st.session_state.history), 1):
            if i == 1:
                continue

            label = _history_entry_label(item, len(st.session_state.history) - i + 1)
            with st.expander(label):
                if item.get("transcript"):
                    _render_query_bubble(item["transcript"])
                _render_response_result(item, player_id=f"history-{len(st.session_state.history) - i + 1}")

    # ── Empty state ───────────────────────────────────────────────────────────
    elif not (trigger_audio or trigger_text):
        st.markdown(
            """
            <div style="text-align:center;padding:3rem 1rem;color:#aaa;">
                <div style="font-size:3rem;">🎙️</div>
                <div style="font-size:1.1rem;margin-top:0.5rem;">
                    Press the microphone and ask anything about Sunmarke School
                </div>
                <div style="font-size:0.85rem;margin-top:0.5rem;">
                    Admissions · Fees · Curriculum · Facilities · Contact
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
