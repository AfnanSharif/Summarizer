from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "src"))

from meeting_summarizer.analysis import analyze_meeting
from meeting_summarizer.parsing import parse_transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an actionable meeting brief from a transcript")
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--title", default="Meeting brief")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--sentiment", choices=["auto", "vader", "local"], default=os.getenv("SENTIMENT_PROVIDER", "auto"))
    args = parser.parse_args()
    report = analyze_meeting(
        parse_transcript(args.transcript.read_text(encoding="utf-8"), args.transcript.name),
        args.title,
        args.sentiment,
    )
    print(json.dumps(report.to_dict(), indent=2) if args.format == "json" else report.to_markdown())


if __name__ == "__main__":
    main()
