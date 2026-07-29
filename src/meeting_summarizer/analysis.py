from __future__ import annotations

import math
import re
from collections import Counter

from .models import ActionItem, MeetingReport, Segment, SpeakerStats

_WORDS = re.compile(r"[a-z][a-z'-]+")
_STOP = {"about", "after", "again", "also", "and", "are", "because", "been", "before", "but", "can", "could", "for", "from", "have", "into", "just", "more", "our", "should", "that", "the", "their", "then", "there", "they", "this", "was", "we", "were", "will", "with", "would", "you", "your"}
_POSITIVE = {"agree", "approved", "excellent", "good", "great", "happy", "improve", "progress", "ready", "success", "thanks", "valuable", "win"}
_NEGATIVE = {"blocked", "concern", "delay", "difficult", "fail", "issue", "late", "problem", "risk", "stuck", "unclear", "worry"}
_ACTION_PATTERNS = [
    re.compile(r"(?:action(?: item)?\s*[:\-]\s*)(?P<task>.+)", re.I),
    re.compile(r"(?:I(?:'ll| will| can)|let me)\s+(?P<task>.+)", re.I),
    # Keep owner matching case-sensitive so ordinary phrases such as "way to fix"
    # are not mistaken for a person's commitment.
    re.compile(r"\b(?P<owner>[A-Z][\w'-]+)\s+(?:will|to|needs? to|should)\s+(?P<task>.+)"),
]
_DUE = re.compile(r"\b(?:(?:by|before|due)\s+)?(?:tomorrow|next\s+(?:monday|tuesday|wednesday|thursday|friday|week|month)|(?:by|before|due)\s+(?:monday|tuesday|wednesday|thursday|friday|week|month|\d{4}-\d{2}-\d{2}))\b", re.I)


def _words(text: str) -> list[str]:
    return [word for word in _WORDS.findall(text.lower()) if word not in _STOP and len(word) > 2]


def _normalized_composition(positive: float, neutral: float, negative: float) -> tuple[float, float, float]:
    total = max(0.0, positive) + max(0.0, neutral) + max(0.0, negative)
    if total <= 0:
        return 0.0, 1.0, 0.0
    positive_score = round(max(0.0, positive) / total, 3)
    negative_score = round(max(0.0, negative) / total, 3)
    neutral_score = round(max(0.0, 1.0 - positive_score - negative_score), 3)
    return positive_score, neutral_score, negative_score


def _lexicon_sentiment(text: str) -> dict[str, float | str]:
    words = _words(text)
    if not words:
        return {"positive": 0.0, "neutral": 1.0, "negative": 0.0, "compound": 0.0, "provider": "Local transparent lexicon"}
    positive = sum(word in _POSITIVE for word in words)
    negative = sum(word in _NEGATIVE for word in words)
    positive_ratio = positive / len(words)
    negative_ratio = negative / len(words)
    positive_score, neutral_score, negative_score = _normalized_composition(
        positive_ratio,
        max(0.0, 1 - positive_ratio - negative_ratio),
        negative_ratio,
    )
    return {
        "positive": positive_score,
        "neutral": neutral_score,
        "negative": negative_score,
        "compound": round(max(-1.0, min(1.0, (positive - negative) / math.sqrt(len(words)))), 3),
        "provider": "Local transparent lexicon",
    }


def _resolve_sentiment(provider: str = "auto", analyzer=None):
    provider = provider.lower().strip()
    if provider not in {"auto", "vader", "local", "lexicon"}:
        raise ValueError("Sentiment provider must be auto, vader, or local")
    if analyzer is not None:
        return analyzer, "VADER-compatible injected analyzer"
    if provider in {"local", "lexicon"}:
        return None, "Local transparent lexicon"
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as exc:
        if provider == "vader":
            raise RuntimeError("Install vaderSentiment or choose the local sentiment engine") from exc
        return None, "Local transparent lexicon (VADER unavailable)"
    return SentimentIntensityAnalyzer(), "VADER"


def sentiment_scores(text: str, provider: str = "auto", analyzer=None) -> dict[str, float | str]:
    """Return normalized positive/neutral/negative/compound scores with provenance."""
    resolved, provider_name = _resolve_sentiment(provider, analyzer)
    if resolved is None:
        result = _lexicon_sentiment(text)
        result["provider"] = provider_name
        return result
    scores = resolved.polarity_scores(text)
    required = {"pos", "neu", "neg", "compound"}
    if not required <= set(scores):
        raise ValueError("Sentiment analyzer must return pos, neu, neg, and compound")
    positive, neutral, negative = _normalized_composition(
        float(scores["pos"]),
        float(scores["neu"]),
        float(scores["neg"]),
    )
    return {
        "positive": positive,
        "neutral": neutral,
        "negative": negative,
        "compound": round(float(scores["compound"]), 3),
        "provider": provider_name,
    }


def _rank_points(segments: list[Segment], limit: int = 5) -> list[str]:
    frequencies = Counter(word for item in segments for word in _words(item.text))
    candidates = []
    for index, item in enumerate(segments):
        terms = _words(item.text)
        score = sum(frequencies[term] for term in set(terms)) / max(1, len(terms))
        if any(marker in item.text.lower() for marker in ("important", "decided", "risk", "deadline", "goal", "because")):
            score += 2
        candidates.append((score, index, item.text.strip()))
    chosen = sorted(sorted(candidates, reverse=True)[:limit], key=lambda row: row[1])
    return [text for _, _, text in chosen]


def _actions(segments: list[Segment]) -> list[ActionItem]:
    found: list[ActionItem] = []
    seen: set[str] = set()
    for segment in segments:
        for pattern in _ACTION_PATTERNS:
            match = pattern.search(segment.text)
            if not match:
                continue
            task = match.group("task").strip().rstrip(".")
            if len(task) < 5 or task.lower() in seen:
                continue
            owner = match.groupdict().get("owner") or segment.speaker or "Unassigned"
            due_match = _DUE.search(task)
            due = due_match.group(0) if due_match else "Not specified"
            found.append(ActionItem(task=task, owner=owner, due=due, timestamp=segment.start))
            seen.add(task.lower())
            break
    return found


def analyze_meeting(
    segments: list[Segment],
    title: str = "Meeting brief",
    sentiment_provider: str = "auto",
    sentiment_analyzer=None,
) -> MeetingReport:
    if not segments:
        raise ValueError("At least one transcript segment is required")
    points = _rank_points(segments)
    all_words = Counter(word for item in segments for word in _words(item.text))
    topics = [word.title() for word, _ in all_words.most_common(6)]
    decisions = [item.text for item in segments if re.search(r"\b(decided|agreed|approved|decision is|we'll use)\b", item.text, re.I)]
    questions = [item.text for item in segments if "?" in item.text]
    resolved_analyzer, sentiment_name = _resolve_sentiment(sentiment_provider, sentiment_analyzer)
    timeline = []
    for item in segments:
        scores = sentiment_scores(item.text, "local" if resolved_analyzer is None else "auto", resolved_analyzer)
        scores["provider"] = sentiment_name
        compound_score = float(scores["compound"])
        timeline.append(
            {
                "timestamp": item.start,
                "end": item.end,
                "speaker": item.speaker,
                "positive": scores["positive"],
                "neutral": scores["neutral"],
                "negative": scores["negative"],
                "compound": compound_score,
                "label": "positive" if compound_score > .08 else "negative" if compound_score < -.08 else "neutral",
                "provider": sentiment_name,
            }
        )
    compound = round(sum(float(item["compound"]) for item in timeline) / len(timeline), 3)
    label = "positive" if compound > 0.08 else "negative" if compound < -0.08 else "neutral"
    positive, neutral, negative = _normalized_composition(
        sum(float(item["positive"]) for item in timeline),
        sum(float(item["neutral"]) for item in timeline),
        sum(float(item["negative"]) for item in timeline),
    )
    sentiment = {
        "positive": positive,
        "neutral": neutral,
        "negative": negative,
        "compound": compound,
        "label": label,
        "provider": sentiment_name,
    }

    # Calculate speaker statistics
    speaker_data = {}
    for item, timeline_item in zip(segments, timeline):
        speaker = item.speaker or "Unknown"
        if speaker not in speaker_data:
            speaker_data[speaker] = {"segments": 0, "words": 0, "sentiment_sum": 0.0}
        speaker_data[speaker]["segments"] += 1
        speaker_data[speaker]["words"] += len(item.text.split())
        speaker_data[speaker]["sentiment_sum"] += timeline_item["compound"]
    
    speaker_stats = [
        SpeakerStats(
            speaker=k,
            segment_count=v["segments"],
            word_count=v["words"],
            avg_compound_sentiment=round(v["sentiment_sum"] / v["segments"], 3) if v["segments"] > 0 else 0.0
        ) for k, v in speaker_data.items()
    ]
    speaker_stats.sort(key=lambda x: x.word_count, reverse=True)

    summary = " ".join(points[:3])
    if len(summary) > 700:
        summary = summary[:697].rsplit(" ", 1)[0] + "…"
    return MeetingReport(
        title=title,
        executive_summary=summary,
        key_points=points,
        topics=topics,
        decisions=decisions,
        action_items=_actions(segments),
        questions=questions,
        sentiment=sentiment,
        sentiment_timeline=timeline,
        speaker_stats=speaker_stats,
        transcript=segments,
    )
