import unittest

from app.metrics import (
    compression_ratio,
    grounding_score,
    percentile,
    rouge_l,
    rouge_n,
)


class MetricsTests(unittest.TestCase):
    def test_rouge_identical_and_disjoint(self):
        text = "Very professional and punctual service."
        self.assertEqual(rouge_n(text, text, 1), 1.0)
        self.assertEqual(rouge_n(text, text, 2), 1.0)
        self.assertEqual(rouge_l(text, text), 1.0)
        self.assertEqual(rouge_n("Friendly staff", "broken and noisy", 1), 0.0)
        self.assertEqual(rouge_l("Friendly staff", "broken and noisy"), 0.0)

    def test_rouge_partial_overlap(self):
        score = rouge_n("great service today", "great service yesterday", 1)
        self.assertGreater(score, 0.5)
        self.assertLess(score, 1.0)
        lcs = rouge_l("great service today", "great service yesterday")
        self.assertGreater(lcs, 0.5)
        self.assertLess(lcs, 1.0)

    def test_grounding_penalizes_invented_content_words(self):
        source = "provider Demo review count 2 5/5 very professional and punctual 4/5 fair price"
        self.assertEqual(grounding_score("• Very professional and punctual.", source), 1.0)
        score = grounding_score("• Very professional and invented nonsense.", source)
        self.assertAlmostEqual(score, 1 / 3, places=3)

    def test_compression_ratio_and_percentile(self):
        self.assertAlmostEqual(compression_ratio("• great service", "great service overall today"), 0.5, places=3)
        self.assertEqual(compression_ratio("", "some source words"), 0.0)
        self.assertEqual(percentile([10, 20, 30, 40], 50), 25.0)
        self.assertEqual(percentile([5], 95), 5.0)
        self.assertEqual(percentile([], 95), 0.0)


if __name__ == "__main__":
    unittest.main()
