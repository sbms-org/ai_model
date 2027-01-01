import unittest
from pathlib import Path

import evaluate
from app.config import Settings
from app.data import load_dataset, split_groups
from app.summarizer import ReviewSummarizer

ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT / "data" / "seed_reviews.jsonl"
ARTIFACT_DIR = ROOT / "artifacts"


class EvaluationTests(unittest.TestCase):
    def test_sentiment_consistency(self):
        self.assertTrue(evaluate.sentiment_consistent("• Very professional and punctual.", 4.5))
        self.assertFalse(evaluate.sentiment_consistent("• Rude and careless.", 4.5))
        self.assertTrue(evaluate.sentiment_consistent("• Overcharged and noisy.", 1.5))
        self.assertTrue(evaluate.sentiment_consistent("• Mixed feedback.", 3.0))

    def test_deterministic_evaluation_passes_thresholds(self):
        settings = Settings.from_env(artifact_dir=ARTIFACT_DIR)
        groups, _ = load_dataset(SEED_PATH)
        _train, eval_groups = split_groups(groups, 0.25)
        summarizer = ReviewSummarizer(settings=settings)
        report = evaluate.evaluate_groups(eval_groups, summarizer, settings)
        aggregate = report["aggregate"]
        self.assertGreaterEqual(aggregate["rouge1"], 0.30)
        self.assertGreaterEqual(aggregate["rougeL"], 0.25)
        self.assertGreaterEqual(aggregate["grounding"], 0.90)
        self.assertGreaterEqual(aggregate["sentimentAccuracy"], 0.75)
        self.assertLessEqual(aggregate["compressionRatio"], 0.75)
        self.assertLessEqual(aggregate["latencyP95Ms"], 2500)
        self.assertLessEqual(aggregate["maxSummaryChars"], settings.max_summary_chars)
        self.assertTrue(all(item["summary"].startswith("• ") for item in report["items"]))


if __name__ == "__main__":
    unittest.main()
