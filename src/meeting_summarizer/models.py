from dataclasses import asdict, dataclass, field

@dataclass(frozen=True)
class SpeakerStats:
    speaker: str
    segment_count: int
    word_count: int
    avg_compound_sentiment: float

@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass(frozen=True)
class ActionItem:
    task: str
    owner: str = "Unassigned"
    due: str = "Not specified"
    timestamp: float | None = None


@dataclass
class MeetingReport:
    title: str
    executive_summary: str
    key_points: list[str]
    topics: list[str]
    decisions: list[str]
    action_items: list[ActionItem]
    questions: list[str]
    sentiment: dict[str, float | str]
    sentiment_timeline: list[dict]
    speaker_stats: list[SpeakerStats] = field(default_factory=list)
    transcript: list[Segment] = field(default_factory=list)
    provider: str = "Offline extractive engine"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        actions = "\n".join(f"- [ ] {a.task} — **{a.owner}** · {a.due}" for a in self.action_items) or "- None detected"
        decisions = "\n".join(f"- {item}" for item in self.decisions) or "- None detected"
        questions = "\n".join(f"- {item}" for item in self.questions) or "- None detected"
        points = "\n".join(f"- {item}" for item in self.key_points)
        mood = (
            f"{str(self.sentiment.get('label', 'unknown')).title()} · compound {float(self.sentiment.get('compound', 0)):+.3f} · "
            f"positive {float(self.sentiment.get('positive', 0)):.1%} · neutral {float(self.sentiment.get('neutral', 0)):.1%} · "
            f"negative {float(self.sentiment.get('negative', 0)):.1%} · {self.sentiment.get('provider', 'unknown engine')}"
        )
        timeline = "\n".join(
            "| "
            + f"{int(float(row['timestamp'])) // 60:02d}:{int(float(row['timestamp'])) % 60:02d}"
            + " | "
            + str(row.get("speaker", "Speaker")).replace("|", "&#124;")
            + f" | {float(row['positive']):.3f} | {float(row['neutral']):.3f}"
            + f" | {float(row['negative']):.3f} | {float(row['compound']):+.3f} |"
            for row in self.sentiment_timeline
        )
        timeline_table = (
            "| Time | Speaker | Positive | Neutral | Negative | Compound |\n"
            "|---|---|---:|---:|---:|---:|\n"
            f"{timeline or '| — | — | 0 | 0 | 0 | 0 |'}"
        )
        return f"""# {self.title}

## Executive summary

{self.executive_summary}

## Key points

{points}

## Decisions

{decisions}

## Action items

{actions}

## Open questions

{questions}

## Wording sentiment

{mood}

### Sentiment timeline

{timeline_table}

_Generated with {self.provider}; verify important commitments against the transcript._
"""
