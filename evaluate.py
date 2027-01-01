#!/usr/bin/env python3
"""Evaluate the review summarizer with ROUGE-style, grounding, length and latency gates.

References come from the deterministic extractive teacher on the held-out
provider split. Grounding, sentiment consistency, compression ratio and latency
are measured independently of the reference, so a seq2seq model that invents
facts or drifts in polarity fails the gate even when ROUGE looks acceptable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from app.config import DEFAULT_ARTIFACT_DIR, Settings
from app.data import ProviderGroup, load_dataset, split_groups
from app.metrics import (
    compression_ratio,
    grounding_score,
    metric_tokens,
    percentile,
    rouge_l,
    rouge_n,
)
from app.summarizer import ReviewSummarizer, extractive_summary, source_for_grounding

POSITIVE_CUES = {
    "affordable", "amazing", "careful", "carefully", "clean", "clear", "courteous",
    "excellent", "fair", "fast", "fixed", "friendly", "good", "great", "hardworking",
    "helpful", "honest", "improved", "kind", "knowledgeable", "neat", "organised",
    "organized", "patient", "perfect", "professional", "punctual", "quick", "reliable",
    "responsive", "safely", "satisfied", "smooth", "sparkled", "thorough", "tidy",
    "useful", "value", "well",
}
NEGATIVE_CUES = {
    "bad", "broken", "cancel", "cancelled", "careless", "complained", "damaged", "damp",
    "delay", "delayed", "dirty", "drips", "expensive", "hard", "late", "missed", "missing",
    "noisy", "overcharged", "poor", "problem", "rude", "scratched", "slow", "surprise",
    "tripping", "unprofessional", "warning", "worst",
}
NEGATIONS = {"no", "not", "never", "without"}


def polarity_counts(text: str) -> tuple[int, int]:
    tokens = metric_tokens(text)
    positive = 0
    negative = 0
    previous = ""
    for token in tokens:
        if token in POSITIVE_CUES and previous not in NEGATIONS:
            positive += 1
        if token in NEGATIVE_CUES and previous not in NEGATIONS:
            negative += 1
        previous = token
    return positive, negative


def sentiment_consistent(summary: str, average_rating: float) -> bool:
    if average_rating >= 3.5:
        positive, negative = polarity_counts(summary)
        return positive > 0 and positive >= negative
    if average_rating <= 2.5:
        positive, negative = polarity_counts(summary)
        return negative > 0 and negative >= positive
    return True


def evaluate_groups(
    groups: Sequence[ProviderGroup],
    summarizer: ReviewSummarizer,
    settings: Settings,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for group in groups:
        reviews = group.to_summary_reviews()
        reference = extractive_summary(
            group.provider_name,
            reviews,
            max_reviews=settings.default_max_reviews,
            max_chars=settings.default_max_chars,
            max_bullets=settings.default_max_bullets,
            max_summary_chars=settings.max_summary_chars,
        )["summary"]

        started = time.perf_counter()
        result = summarizer.summarize(
            group.provider_id,
            group.provider_name,
            reviews,
            max_reviews=settings.default_max_reviews,
            max_chars=settings.default_max_chars,
            max_bullets=settings.default_max_bullets,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        summary = result["summary"]
        source_text = source_for_grounding(group.provider_name, reviews)
        comments_text = " ".join(review["comment"] or "" for review in reviews)

        items.append(
            {
                "providerId": group.provider_id,
                "providerName": group.provider_name,
                "reviewCount": result["reviewCount"],
                "backend": result["backend"],
                "summary": summary,
                "rouge1": rouge_n(summary, reference, 1),
                "rouge2": rouge_n(summary, reference, 2),
                "rougeL": rouge_l(summary, reference),
                "grounding": grounding_score(summary, source_text),
                "compressionRatio": compression_ratio(summary, comments_text),
                "sentimentConsistent": sentiment_consistent(summary, result["averageRating"]),
                "summaryChars": len(summary),
                "latencyMs": latency_ms,
            }
        )

    def mean(key: str) -> float:
        values = [float(item[key]) for item in items]
        return round(sum(values) / len(values), 4) if values else 0.0

    aggregate = {
        "providers": len(items),
        "rouge1": mean("rouge1"),
        "rouge2": mean("rouge2"),
        "rougeL": mean("rougeL"),
        "grounding": mean("grounding"),
        "compressionRatio": mean("compressionRatio"),
        "sentimentAccuracy": round(
            sum(1 for item in items if item["sentimentConsistent"]) / len(items), 4
        )
        if items
        else 0.0,
        "latencyP50Ms": percentile([item["latencyMs"] for item in items], 50),
        "latencyP95Ms": percentile([item["latencyMs"] for item in items], 95),
        "maxSummaryChars": max((item["summaryChars"] for item in items), default=0),
    }
    return {"aggregate": aggregate, "items": items}


def run_evaluation(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env(artifact_dir=out_dir)
    groups, stats = load_dataset(Path(args.data), drop_pii=True)
    _train_groups, eval_groups = split_groups(groups, eval_ratio=args.eval_ratio)
    if not eval_groups:
        print("No evaluation providers available.", file=sys.stderr)
        return 1

    summarizer = ReviewSummarizer(settings=settings)
    report = evaluate_groups(eval_groups, summarizer, settings)
    aggregate = report["aggregate"]

    checks = {
        "rouge1": aggregate["rouge1"] >= args.min_rouge1,
        "rouge2": aggregate["rouge2"] >= args.min_rouge2,
        "rougeL": aggregate["rougeL"] >= args.min_rouge_l,
        "grounding": aggregate["grounding"] >= args.min_grounding,
        "sentimentAccuracy": aggregate["sentimentAccuracy"] >= args.min_sentiment,
        "compressionRatio": aggregate["compressionRatio"] <= args.max_compression_ratio,
        "latencyP95Ms": aggregate["latencyP95Ms"] <= args.max_latency_p95_ms,
        "summaryLength": aggregate["maxSummaryChars"] <= settings.max_summary_chars,
    }
    passed = all(checks.values())

    output = {
        "passed": passed,
        "backend": summarizer.backend,
        "modelVersion": summarizer.model_version,
        "dataset": {
            "name": Path(args.data).name,
            "cleaning_stats": stats,
            "train_providers": len(_train_groups),
            "eval_providers": len(eval_groups),
        },
        "thresholds": {
            "minRouge1": args.min_rouge1,
            "minRouge2": args.min_rouge2,
            "minRougeL": args.min_rouge_l,
            "minGrounding": args.min_grounding,
            "minSentimentAccuracy": args.min_sentiment,
            "maxCompressionRatio": args.max_compression_ratio,
            "maxLatencyP95Ms": args.max_latency_p95_ms,
        },
        "checks": checks,
        "aggregate": aggregate,
        "items": report["items"],
    }
    (out_dir / "eval_report.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: output[k] for k in ("passed", "backend", "checks", "aggregate")}, indent=2))
    return 0 if passed else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the ServiceBook review summarizer")
    parser.add_argument("--data", default="data/seed_reviews.jsonl")
    parser.add_argument("--out", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--eval-ratio", type=float, default=0.25)
    parser.add_argument("--min-rouge1", type=float, default=0.30)
    parser.add_argument("--min-rouge2", type=float, default=0.10)
    parser.add_argument("--min-rouge-l", type=float, default=0.25)
    parser.add_argument("--min-grounding", type=float, default=0.90)
    parser.add_argument("--min-sentiment", type=float, default=0.75)
    parser.add_argument("--max-compression-ratio", type=float, default=0.75)
    parser.add_argument("--max-latency-p95-ms", type=float, default=2500.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_evaluation(parse_args()))
