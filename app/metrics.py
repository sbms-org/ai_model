"""Evaluation metrics implemented from scratch (ROUGE-style + grounding)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List, Sequence, Set

from .tokenizer import tokenize

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "hers", "him", "his", "i",
    "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "ours", "she", "so", "that", "the", "their", "theirs", "them",
    "then", "there", "these", "they", "this", "those", "to", "too", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your", "yours", "also", "very", "just", "did", "does",
    "do", "not", "no", "can", "could", "should", "than", "up", "out", "about",
}

# Structural words introduced by the summarizer's own framing, not factual
# claims. Excluding them from the grounding denominator avoids treating
# "average rating from N reviews" as an invented fact while still requiring
# every content word and number in the summary to appear in the source.
TEMPLATE_WORDS = {
    "average", "rating", "ratings", "review", "reviews", "received",
    "overall", "based", "summary", "bullet", "bullets", "provider",
}


def metric_tokens(text: str) -> List[str]:
    return [
        token
        for token in tokenize(text)
        if token and any(char.isalnum() for char in token)
    ]


def content_tokens(text: str) -> List[str]:
    return [token for token in metric_tokens(text) if token not in STOPWORDS]


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))


def _f1(overlap: int, candidate_total: int, reference_total: int) -> float:
    if candidate_total == 0 or reference_total == 0 or overlap == 0:
        return 0.0
    precision = overlap / candidate_total
    recall = overlap / reference_total
    return 2 * precision * recall / (precision + recall)


def rouge_n(candidate: str, reference: str, n: int) -> float:
    candidate_tokens = metric_tokens(candidate)
    reference_tokens = metric_tokens(reference)
    cand_grams = _ngrams(candidate_tokens, n)
    ref_grams = _ngrams(reference_tokens, n)
    overlap = sum((cand_grams & ref_grams).values())
    return round(_f1(overlap, sum(cand_grams.values()), sum(ref_grams.values())), 4)


def lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0] * (len(right) + 1)
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[index] = previous[index - 1] + 1
            else:
                current[index] = max(previous[index], current[index - 1])
        previous = current
    return previous[-1]


def rouge_l(candidate: str, reference: str) -> float:
    candidate_tokens = metric_tokens(candidate)
    reference_tokens = metric_tokens(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    lcs = lcs_length(candidate_tokens, reference_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(candidate_tokens)
    recall = lcs / len(reference_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def grounding_score(summary: str, source_text: str) -> float:
    """Fraction of factual content tokens in `summary` found in `source_text`."""
    source_tokens: Set[str] = set(metric_tokens(source_text))
    summary_tokens = [
        token
        for token in metric_tokens(summary)
        if token not in STOPWORDS and token not in TEMPLATE_WORDS
    ]
    if not summary_tokens:
        return 1.0
    grounded = sum(1 for token in summary_tokens if token in source_tokens)
    return round(grounded / len(summary_tokens), 4)


def compression_ratio(summary: str, source_comments: str) -> float:
    summary_words = len(metric_tokens(summary))
    source_words = len(metric_tokens(source_comments))
    if source_words == 0:
        return 0.0 if summary_words == 0 else 1.0
    return round(summary_words / source_words, 4)


def percentile(values: Iterable[float], pct: float) -> float:
    items = sorted(float(value) for value in values)
    if not items:
        return 0.0
    if len(items) == 1:
        return round(items[0], 3)
    rank = (len(items) - 1) * max(0.0, min(pct, 100.0)) / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(items[lower], 3)
    weight = rank - lower
    return round(items[lower] * (1 - weight) + items[upper] * weight, 3)


def remove_quotes(text: str) -> str:
    return re.sub(r"^[•\-\*\s]+", "", text, flags=re.MULTILINE)
