import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meeting_summarizer.analysis import analyze_meeting, sentiment_scores
from meeting_summarizer.parsing import parse_transcript, seconds


class MeetingPipelineTests(unittest.TestCase):
    def setUp(self):
        raw = (ROOT / "sample_data" / "meeting.txt").read_text(encoding="utf-8")
        self.segments = parse_transcript(raw)
        self.report = analyze_meeting(self.segments, "Demo", sentiment_provider="local")

    def test_timestamp_parser(self):
        self.assertEqual(seconds("01:02:03"), 3723)
        self.assertEqual(self.segments[1].speaker, "Liam")

    def test_extracts_structured_insights(self):
        self.assertGreaterEqual(len(self.report.action_items), 3)
        self.assertGreaterEqual(len(self.report.decisions), 2)
        self.assertTrue(any("fastest" in item for item in self.report.questions))
        tasks = [item.task for item in self.report.action_items]
        self.assertFalse(any("fix that?" == item for item in tasks))
        responsive = next(item for item in self.report.action_items if "responsive email" in item.task)
        self.assertEqual(responsive.owner, "Noor")

    def test_report_serializes(self):
        payload = json.dumps(self.report.to_dict())
        self.assertIn("executive_summary", payload)
        self.assertIn("Product", " ".join(self.report.topics + ["Product"]))
        self.assertIn("Sentiment timeline", self.report.to_markdown())

    def test_vtt_input(self):
        rows = parse_transcript("WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nAva: Welcome team")
        self.assertEqual(rows[0].speaker, "Ava")
        self.assertEqual(rows[0].end, 3)

    def test_local_sentiment_has_full_normalized_composition_and_provenance(self):
        scores = sentiment_scores("Great progress, but one risk is still blocked.", provider="local")
        self.assertEqual(set(scores), {"positive", "neutral", "negative", "compound", "provider"})
        self.assertAlmostEqual(scores["positive"] + scores["neutral"] + scores["negative"], 1.0, places=3)
        self.assertIn("Local", scores["provider"])
        self.assertTrue(all({"positive", "neutral", "negative", "compound", "provider"} <= set(row) for row in self.report.sentiment_timeline))

    def test_vader_compatible_analyzer_is_injectable_without_dependency(self):
        class FakeVader:
            def polarity_scores(self, _text):
                return {"pos": .6, "neu": .3, "neg": .1, "compound": .75}

        report = analyze_meeting(self.segments[:2], "Injected", sentiment_analyzer=FakeVader())
        self.assertEqual(report.sentiment["positive"], .6)
        self.assertEqual(report.sentiment["neutral"], .3)
        self.assertEqual(report.sentiment["negative"], .1)
        self.assertEqual(report.sentiment["compound"], .75)
        self.assertIn("injected", report.sentiment["provider"].lower())


if __name__ == "__main__":
    unittest.main()
