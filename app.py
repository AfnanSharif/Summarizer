from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "src"))

from meeting_summarizer.analysis import analyze_meeting
from meeting_summarizer.gemini import enhance_with_gemini, enhance_with_openai
from meeting_summarizer.parsing import parse_transcript
from meeting_summarizer.providers import transcribe_audio

st.set_page_config(page_title="MinuteMind", page_icon="✦", layout="wide")
st.markdown("""
<style>
.stApp{background:linear-gradient(145deg,#07111f,#0b1727 60%,#102333);color:#edf8f7}
.hero{padding:2rem 2.2rem;border-radius:25px;background:linear-gradient(110deg,#0d766e55,#17255488);border:1px solid #2dd4bf55;margin-bottom:1rem;animation:minute-arrive .55s ease-out both,minute-pulse 8s ease-in-out infinite}
.hero h1{font-size:3rem;margin:.1rem 0;color:#ccfbf1}.badge{color:#5eead4;text-transform:uppercase;letter-spacing:.16em;font-size:.8rem}
[data-testid="stMetric"]{background:#0f2531;border:1px solid #234553;padding:1rem;border-radius:16px}
@keyframes minute-arrive{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:translateY(0)}}
@keyframes minute-pulse{50%{border-color:#5eead477;box-shadow:0 18px 48px #0d948826}}
@media (prefers-reduced-motion: reduce){.hero{animation:none!important}}
</style><div class="hero"><span class="badge">Meeting intelligence, without the busywork</span><h1>MinuteMind</h1><p>Turn transcripts and recordings into decisions, owners, open questions, and a shareable brief.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Processing")
    transcript_engine = st.selectbox("Audio transcription", ["faster-whisper", "openai"])
    whisper_model = st.selectbox("Local Whisper model", ["tiny", "base", "small"], index=1)
    summary_options = ["Offline"]
    if os.getenv("GEMINI_API_KEY"):
        summary_options.append("Gemini")
    if os.getenv("OPENAI_API_KEY"):
        summary_options.append("OpenAI")
    summary_engine = st.selectbox("Summary engine", summary_options)
    sentiment_options = {
        "Auto · VADER when installed": "auto",
        "Local transparent lexicon": "local",
        "VADER · require optional package": "vader",
    }
    configured_sentiment = os.getenv("SENTIMENT_PROVIDER", "auto").lower()
    default_sentiment = next((label for label, value in sentiment_options.items() if value == configured_sentiment), next(iter(sentiment_options)))
    sentiment_label = st.selectbox("Sentiment engine", list(sentiment_options), index=list(sentiment_options).index(default_sentiment))
    sentiment_engine = sentiment_options[sentiment_label]
    st.caption("TXT, VTT, and SRT are analyzed entirely offline. Audio providers are optional.")

upload = st.file_uploader("Drop a transcript or recording", type=["txt", "vtt", "srt", "wav", "mp3", "m4a", "mp4"])
sample = st.checkbox("Use the included product-planning sample", value=upload is None)
title = st.text_input("Meeting title", "Product planning sync")

if st.button("Create meeting brief", type="primary", use_container_width=True):
    try:
        if sample:
            raw = (ROOT / "sample_data" / "meeting.txt").read_text(encoding="utf-8")
            segments = parse_transcript(raw, "meeting.txt")
        elif upload is None:
            raise ValueError("Upload a file or choose the sample")
        elif Path(upload.name).suffix.lower() in {".txt", ".vtt", ".srt"}:
            segments = parse_transcript(upload.getvalue().decode("utf-8"), upload.name)
        else:
            with tempfile.TemporaryDirectory() as folder:
                audio_path = Path(folder) / ("meeting" + Path(upload.name).suffix.lower())
                audio_path.write_bytes(upload.getvalue())
                segments = transcribe_audio(audio_path, transcript_engine, whisper_model)
        report = analyze_meeting(segments, title, sentiment_engine)
        if summary_engine == "Gemini":
            report = enhance_with_gemini(report, segments)
        elif summary_engine == "OpenAI":
            report = enhance_with_openai(report, segments)
        st.session_state["report"] = report
    except Exception as exc:
        st.error(str(exc))

if report := st.session_state.get("report"):
    duration = max(item.end for item in report.transcript)
    cols = st.columns(4)
    cols[0].metric("Duration", f"{duration / 60:.1f} min")
    cols[1].metric("Actions", len(report.action_items))
    cols[2].metric("Decisions", len(report.decisions))
    cols[3].metric("Tone", str(report.sentiment["label"]).title(), f"{float(report.sentiment['compound']):+.2f}")
    overview, actions, mood, participants, transcript = st.tabs(["Brief", "Actions & questions", "Mood timeline", "Participants", "Transcript"])
    with overview:
        st.subheader("Executive summary")
        st.write(report.executive_summary)
        left, right = st.columns(2)
        with left:
            st.subheader("Key points")
            for item in report.key_points:
                st.markdown(f"- {item}")
        with right:
            st.subheader("Topics")
            st.write(" · ".join(report.topics))
            st.subheader("Decisions")
            for item in report.decisions or ["No explicit decision detected"]:
                st.success(item)
    with actions:
        for item in report.action_items:
            st.checkbox(f"{item.task} — {item.owner} · {item.due}", key=f"task-{item.timestamp}-{item.task}")
        st.subheader("Open questions")
        for item in report.questions or ["No explicit questions detected"]:
            st.warning(item)
    with mood:
        st.caption(f"Engine: {report.sentiment.get('provider', 'unknown')} · wording signal only, not participant intent or mental state")
        score_columns = st.columns(4)
        score_columns[0].metric("Positive", f"{float(report.sentiment['positive']):.1%}")
        score_columns[1].metric("Neutral", f"{float(report.sentiment['neutral']):.1%}")
        score_columns[2].metric("Negative", f"{float(report.sentiment['negative']):.1%}")
        score_columns[3].metric("Compound", f"{float(report.sentiment['compound']):+.3f}")
        chart_rows = [
            {
                "timestamp": float(item["timestamp"]),
                "positive": float(item["positive"]),
                "neutral": float(item["neutral"]),
                "negative": float(item["negative"]),
                "compound": float(item["compound"]),
            }
            for item in report.sentiment_timeline
        ]
        st.line_chart(chart_rows, x="timestamp", y=["positive", "neutral", "negative", "compound"], use_container_width=True)
        with st.expander("Segment-level sentiment data"):
            st.dataframe(report.sentiment_timeline, use_container_width=True, hide_index=True)

    with participants:
        st.subheader("Speaker Statistics")
        if not report.speaker_stats:
            st.info("No speaker metadata found in transcript.")
        else:
            p_cols = st.columns(len(report.speaker_stats[:4]) or 1)
            for i, stat in enumerate(report.speaker_stats[:4]):
                with p_cols[i]:
                    st.metric(stat.speaker, f"{stat.word_count} words", f"{stat.segment_count} segments")
            
            st.markdown("### Detailed Breakdown")
            st.dataframe([
                {"Speaker": s.speaker, "Words": s.word_count, "Segments": s.segment_count, "Avg Sentiment": s.avg_compound_sentiment}
                for s in report.speaker_stats
            ], use_container_width=True, hide_index=True)

    with transcript:
        for item in report.transcript:
            st.markdown(f"`{int(item.start)//60:02d}:{int(item.start)%60:02d}` **{item.speaker}** — {item.text}")
    d1, d2 = st.columns(2)
    d1.download_button("Download Markdown", report.to_markdown(), "meeting-brief.md", use_container_width=True)
    d2.download_button("Download JSON", json.dumps(report.to_dict(), indent=2), "meeting-brief.json", "application/json", use_container_width=True)
