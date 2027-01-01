import tempfile
import unittest
from pathlib import Path

from app.summarizer import (
    ReviewSummarizer,
    extractive_summary,
    format_review_input,
    source_for_grounding,
)

REVIEWS = [
    {"id": "1", "rating": 5, "comment": "Abebe arrived on time and fixed the leak quickly."},
    {"id": "2", "rating": 5, "comment": "Very professional and tidy. He explained everything clearly."},
    {"id": "3", "rating": 5, "comment": "Friendly service at a fair price."},
    {"id": "4", "rating": 2, "comment": "The tap still drips after the repair."},
]

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class SummarizerTests(unittest.TestCase):
    def setUp(self):
        self.summarizer = ReviewSummarizer(artifact_dir=ARTIFACT_DIR)

    def test_summary_contract_and_bullets(self):
        result = self.summarizer.summarize("p1", "Abebe Plumbing", REVIEWS, max_bullets=3)
        self.assertEqual(result["source"], "ai_model")
        self.assertEqual(result["providerId"], "p1")
        self.assertEqual(result["reviewCount"], 4)
        self.assertEqual(result["modelVersion"], "sbrev-hybrid-v1")
        self.assertTrue(result["grounded"])
        self.assertGreaterEqual(result["groundingScore"], 0.85)
        bullets = [line for line in result["summary"].splitlines() if line.strip()]
        self.assertTrue(1 <= len(bullets) <= 3)
        self.assertTrue(all(line.startswith("• ") for line in bullets))
        self.assertLessEqual(len(result["summary"]), 600)
        self.assertIn(result["backend"], {"hybrid-extractive", "seq2seq"})
        self.assertGreaterEqual(result["latencyMs"], 0)

    def test_pii_is_redacted_and_not_echoed(self):
        reviews = [
            {"id": "1", "rating": 5, "comment": "Call 0911223344 or email jane@example.com for great service."},
            {"id": "2", "rating": 5, "comment": "Very professional and punctual. Friendly and tidy work."},
        ]
        result = self.summarizer.summarize("p1", "Demo", reviews)
        self.assertNotIn("0911223344", result["summary"])
        self.assertNotIn("jane@example.com", result["summary"])
        self.assertNotIn("[phone]", result["summary"])
        self.assertIn("professional", result["summary"].lower())

    def test_fallback_when_no_written_comments(self):
        reviews = [
            {"id": "1", "rating": 5, "comment": None},
            {"id": "2", "rating": 2, "comment": "   "},
        ]
        result = self.summarizer.summarize("p1", "Demo", reviews)
        self.assertIn("2 reviews received", result["summary"])
        self.assertIn("2 to 5 out of 5", result["summary"])
        self.assertTrue(result["grounded"])

    def test_respects_max_reviews_max_bullets_and_chars(self):
        long_reviews = [
            {"id": str(i), "rating": 5, "comment": f"Review number {i} was very professional and very helpful."}
            for i in range(10)
        ]
        result = self.summarizer.summarize(
            "p1",
            "Demo",
            long_reviews,
            max_reviews=4,
            max_bullets=2,
            max_chars=250,
        )
        self.assertEqual(result["reviewCount"], 4)
        self.assertLessEqual(result["bullets"], 2)
        self.assertLessEqual(len(result["summary"]), 600)

    def test_invalid_or_empty_reviews_raise(self):
        with self.assertRaises(ValueError):
            self.summarizer.summarize("p1", "Demo", [])
        with self.assertRaises(ValueError):
            self.summarizer.summarize("p1", "Demo", [{"rating": 9, "comment": "bad"}])

    def test_missing_artifacts_still_ready_with_extractive_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            summarizer = ReviewSummarizer(artifact_dir=Path(tmp))
        self.assertEqual(summarizer.backend, "hybrid-extractive")
        health = summarizer.health()
        self.assertTrue(health["ready"])
        self.assertEqual(health["status"], "ok")
        self.assertIn("modelVersion", health)

    def test_format_input_and_extractive_reference(self):
        text = format_review_input(REVIEWS, max_reviews=2)
        self.assertEqual(len(text.splitlines()), 2)
        self.assertIn("5/5:", text.splitlines()[0])
        reference = extractive_summary("Abebe Plumbing", REVIEWS)
        source = source_for_grounding("Abebe Plumbing", REVIEWS)
        self.assertIn("review count 4", source)
        self.assertTrue(reference["summary"].startswith("• "))

    def test_seq2seq_output_formatting(self):
        formatted = ReviewSummarizer._format_seq2seq_output(
            "great service. friendly staff. fair price. extra sentence.",
            max_bullets=3,
            max_summary_chars=600,
        )
        lines = formatted.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(line.startswith("• ") for line in lines))


if __name__ == "__main__":
    unittest.main()
