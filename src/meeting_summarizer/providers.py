from __future__ import annotations

import os
from pathlib import Path

from .models import Segment


def transcribe_audio(path: str | Path, provider: str = "faster-whisper", model: str = "base") -> list[Segment]:
    path = Path(path)
    if provider == "faster-whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install faster-whisper for local audio transcription") from exc
        engine = WhisperModel(model, device="cpu", compute_type="int8")
        rows, _ = engine.transcribe(str(path), vad_filter=True)
        return [Segment(float(row.start), float(row.end), "Speaker", row.text.strip()) for row in rows]
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not configured")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai for hosted transcription") from exc
        with path.open("rb") as handle:
            result = OpenAI().audio.transcriptions.create(model=os.getenv("OPENAI_TRANSCRIBE_MODEL", "whisper-1"), file=handle, response_format="verbose_json")
        segments = getattr(result, "segments", None) or []
        return [Segment(float(row.start), float(row.end), "Speaker", row.text.strip()) for row in segments]
    raise ValueError(f"Unknown transcription provider: {provider}")
