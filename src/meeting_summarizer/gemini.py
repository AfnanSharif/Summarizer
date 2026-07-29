from __future__ import annotations

import json
import os

from .models import MeetingReport, Segment


def enhance_with_gemini(report: MeetingReport, segments: list[Segment]) -> MeetingReport:
    """Optionally replace narrative fields while retaining deterministic analytics."""
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not configured")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Install google-genai to use Gemini") from exc
    transcript = "\n".join(f"[{s.start:.0f}s] {s.speaker}: {s.text}" for s in segments)
    prompt = f"""Return only JSON with keys executive_summary, key_points (array), decisions (array), questions (array).
Summarize faithfully; do not invent owners, dates, decisions, or facts. Transcript:\n{transcript}"""
    response = genai.Client(api_key=os.environ["GEMINI_API_KEY"]).models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"), contents=prompt
    )
    raw = (response.text or "").strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(raw)
    report.executive_summary = str(data["executive_summary"])
    report.key_points = [str(item) for item in data.get("key_points", [])]
    report.decisions = [str(item) for item in data.get("decisions", [])]
    report.questions = [str(item) for item in data.get("questions", [])]
    report.provider = "Gemini + offline analytics"
    return report


def enhance_with_openai(report: MeetingReport, segments: list[Segment]) -> MeetingReport:
    """Optional GPT narrative enhancement with deterministic actions/sentiment retained."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install openai to use hosted summarization") from exc
    transcript = "\n".join(f"[{s.start:.0f}s] {s.speaker}: {s.text}" for s in segments)
    response = OpenAI().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": "Summarize meetings faithfully. Never invent facts, decisions, owners, or dates. Return valid JSON only."},
            {"role": "user", "content": f"Return executive_summary, key_points, decisions, and questions. Transcript:\n{transcript}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    data = json.loads(response.choices[0].message.content)
    report.executive_summary = str(data["executive_summary"])
    report.key_points = [str(item) for item in data.get("key_points", [])]
    report.decisions = [str(item) for item in data.get("decisions", [])]
    report.questions = [str(item) for item in data.get("questions", [])]
    report.provider = "OpenAI + offline analytics"
    return report
