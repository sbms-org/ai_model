import json
import tempfile
import unittest
from pathlib import Path

from app.data import (
    clean_records,
    clean_text,
    split_groups,
    group_reviews,
    load_dataset,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_reviews.jsonl"


class DataTests(unittest.TestCase):
    def test_seed_dataset_cleaning_and_pii_filtering(self):
        groups, stats = load_dataset(SEED_PATH)
        self.assertEqual(stats["input"], 50)
        self.assertEqual(stats["dropped_pii"], 2)
        self.assertEqual(stats["kept"], 48)
        self.assertEqual(len(groups), 8)
        comments = [
            review.comment
            for group in groups
            for review in group.reviews
            if review.comment
        ]
        self.assertFalse(any("@" in comment for comment in comments))
        self.assertFalse(any("0911223344" in comment for comment in comments))

    def test_clean_records_redacts_or_drops_pii(self):
        raw = [
            {
                "provider_id": "p1",
                "provider_name": "  Provider   One  ",
                "review_id": "r1",
                "rating": 5,
                "comment": "Call 0911223344, great service and very professional.",
            },
            {
                "provider_id": "p1",
                "provider_name": "Provider One",
                "review_id": "r2",
                "rating": 4,
                "comment": "ok",
            },
            {
                "provider_id": "p1",
                "review_id": "r3",
                "rating": 9,
                "comment": "Invalid rating should be dropped.",
            },
            {
                "provider_id": "p1",
                "review_id": "r4",
                "rating": 4,
                "comment": None,
            },
            {
                "provider_id": "p1",
                "review_id": "r4",
                "rating": 4,
                "comment": "Duplicate review id.",
            },
        ]
        dropped, stats = clean_records(raw, drop_pii=True)
        self.assertEqual(stats["dropped_pii"], 1)
        self.assertEqual(stats["dropped_invalid_rating"], 1)
        self.assertEqual(stats["dropped_duplicate"], 1)
        self.assertEqual([record.review_id for record in dropped], ["r2", "r4"])
        self.assertIsNone(dropped[0].comment)  # short comment cleared
        self.assertIsNone(dropped[1].comment)
        self.assertEqual(dropped[0].provider_name, "Provider One")

        kept, stats_redacted = clean_records(raw[:1], drop_pii=False)
        self.assertEqual(stats_redacted["kept"], 1)
        self.assertIn("[phone]", kept[0].comment)
        self.assertNotIn("0911223344", kept[0].comment)

    def test_group_reviews_sorted_and_deterministic(self):
        raw = [
            {"provider_id": "b", "provider_name": "B", "review_id": "2", "rating": 4, "comment": "Good service overall."},
            {"provider_id": "a", "provider_name": "A", "review_id": "1", "rating": 5, "comment": "Excellent work done."},
            {"provider_id": "b", "provider_name": "B", "review_id": "1", "rating": 5, "comment": "Great work done."},
        ]
        records, _ = clean_records(raw)
        groups = group_reviews(records)
        self.assertEqual([group.provider_id for group in groups], ["a", "b"])
        self.assertEqual([review.review_id for review in groups[1].reviews], ["1", "2"])

    def test_split_groups_is_deterministic_disjoint_and_non_empty(self):
        groups, _ = load_dataset(SEED_PATH)
        train_a, eval_a = split_groups(groups, 0.25)
        train_b, eval_b = split_groups(groups, 0.25)
        self.assertEqual([g.provider_id for g in train_a], [g.provider_id for g in train_b])
        self.assertEqual([g.provider_id for g in eval_a], [g.provider_id for g in eval_b])
        self.assertTrue(train_a and eval_a)
        self.assertEqual(
            len({g.provider_id for g in train_a} & {g.provider_id for g in eval_a}), 0
        )

    def test_json_list_dataset_and_clean_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reviews.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "provider_id": "p",
                            "provider_name": "P",
                            "review_id": "r",
                            "rating": 5,
                            "comment": "Very\u200b useful   service!\n",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            groups, _ = load_dataset(path)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].reviews[0].comment, "Very useful service!")
        self.assertEqual(clean_text(" a\t b "), "a b")


if __name__ == "__main__":
    unittest.main()
