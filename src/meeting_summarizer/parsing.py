from __future__ import annotations

import re

from .models import Segment

_STAMP = re.compile(r"^\[?(?P<stamp>\d{1,2}:\d{2}(?::\d{2})?)\]?\s*(?P<body>.*)$")
_SPEAKER = re.compile(r"^(?P<speaker>[A-Za-z][\w .'-]{0,40}):\s*(?P<text>.+)$")


def seconds(value: str) -> float:
    parts = [float(item.replace(",", ".")) for item in value.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp: {value}")


def _clean_cue(lines: list[str]) -> str:
    return " ".join(line.strip() for line in lines if line.strip() and not line.strip().isdigit())


def parse_transcript(content: str, filename: str = "transcript.txt") -> list[Segment]:
    """Parse VTT/SRT or `[mm:ss] Speaker: text`/plain-text transcripts."""
    content = content.replace("\ufeff", "").strip()
    if not content:
        raise ValueError("Transcript is empty")
    segments: list[Segment] = []
    if "-->" in content:
        blocks = re.split(r"\n\s*\n", content.replace("WEBVTT", "").strip())
        for block in blocks:
            rows = [row.strip() for row in block.splitlines() if row.strip()]
            timing_index = next((i for i, row in enumerate(rows) if "-->" in row), None)
            if timing_index is None:
                continue
            start_raw, end_raw = (part.strip().split()[0] for part in rows[timing_index].split("-->", 1))
            body = _clean_cue(rows[timing_index + 1 :])
            match = _SPEAKER.match(body)
            segments.append(Segment(seconds(start_raw), seconds(end_raw), match.group("speaker") if match else "Speaker", match.group("text") if match else body))
        if segments:
            return segments
    cursor = 0.0
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        stamped = _STAMP.match(line)
        if stamped:
            cursor = seconds(stamped.group("stamp"))
            body = stamped.group("body")
        else:
            body = line
        speaker_match = _SPEAKER.match(body)
        speaker = speaker_match.group("speaker") if speaker_match else "Speaker"
        text = speaker_match.group("text") if speaker_match else body
        if text:
            segments.append(Segment(cursor, cursor + 15.0, speaker, text))
            cursor += 15.0
    if not segments:
        raise ValueError(f"No transcript content could be parsed from {filename}")
    return segments
