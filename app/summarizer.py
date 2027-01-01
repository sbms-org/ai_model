"""Hybrid review summarizer: from-scratch PyTorch seq2seq + deterministic extractive fallback.

The deterministic extractive path is always available (CPU-friendly, no model
weights needed) and is also used as the weak-supervision teacher for training the
small encoder-decoder abstractor. When `artifacts/seq2seq.pt` exists and PyTorch
is installed, model output is accepted only if it passes grounding, length and
PII checks; otherwise the request transparently falls back to the extractive
summary.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import Settings
from .metrics import STOPWORDS, grounding_score, metric_tokens
from .model import TORCH_AVAILABLE, build_model
from .pii import has_pii_placeholder, redact_pii

logger = logging.getLogger("ai_model.summarizer")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•\-\*\u2022]+|\d+[.)])\s*")
_WHITESPACE_RE = re.compile(r"\s+")

MAX_BULLET_CHARS = 220
DIVERSITY_THRESHOLD = 0.65


def _clean_comment(comment: Optional[str]) -> str:
    if not isinstance(comment, str):
        return ""
    return _WHITESPACE_RE.sub(" ", comment).strip()


def prepare_reviews(
    reviews: Sequence[Dict[str, Any]],
    max_reviews: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    """Validate minimally, cap count, and attach redacted text under a char budget."""
    considered: List[Dict[str, Any]] = []
    for raw in list(reviews)[: max(1, int(max_reviews))]:
        if not isinstance(raw, dict):
            continue
        try:
            rating = int(raw.get("rating"))
        except (TypeError, ValueError):
            continue
        if isinstance(raw.get("rating"), bool) or not 1 <= rating <= 5:
            continue
        comment = _clean_comment(raw.get("comment"))
        considered.append(
            {
                "id": str(raw.get("id") or ""),
                "rating": rating,
                "comment": comment or None,
            }
        )

    budget = max(200, int(max_chars))
    used = 0
    for item in considered:
        comment = item.get("comment")
        if not comment:
            continue
        if used == 0:
            trimmed = comment[:budget]
            item["comment"] = trimmed or None
            used += len(trimmed)
        elif used + len(comment) <= budget:
            used += len(comment)
        else:
            # The rating still counts; later comments beyond the char budget
            # are excluded from text selection (mirrors the API-side caps).
            item["text_excluded"] = True
    return considered


def format_review_input(
    reviews: Sequence[Dict[str, Any]],
    max_reviews: int = 40,
    max_chars: int = 3000,
) -> str:
    considered = prepare_reviews(reviews, max_reviews, max_chars)
    lines = []
    for item in considered:
        if item.get("text_excluded"):
            continue
        comment = item.get("comment") or ""
        lines.append(f"{item['rating']}/5: {comment}".strip())
    return "\n".join(lines)


def source_for_grounding(provider_name: str, reviews: Sequence[Dict[str, Any]]) -> str:
    parts = [f"provider {provider_name or ''}", f"review count {len(reviews)}"]
    for item in reviews:
        parts.append(f"{item.get('rating', '')}/5 {item.get('comment') or ''}")
    return " ".join(parts)


def _content_set(text: str) -> set[str]:
    tokens = [token for token in metric_tokens(text) if any(c.isalnum() for c in token)]
    return {token for token in tokens if token not in STOPWORDS and len(token) >= 2 or token.isdigit()}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _split_sentences(comment: str) -> List[str]:
    sentences = []
    for raw in _SENTENCE_SPLIT_RE.split(comment):
        sentence = raw.strip(" \t\r\n-–—•*")
        if len(sentence) < 4:
            continue
        if len(sentence) > MAX_BULLET_CHARS:
            clipped = sentence[:MAX_BULLET_CHARS]
            if " " in clipped:
                clipped = clipped.rsplit(" ", 1)[0]
            sentence = clipped.rstrip(" ,;:") + ("…" if not clipped.endswith((".", "!", "?")) else "")
        sentences.append(sentence)
    return sentences


def extractive_summary(
    provider_name: str,
    reviews: Sequence[Dict[str, Any]],
    *,
    max_reviews: int = 40,
    max_chars: int = 3000,
    max_bullets: int = 4,
    max_summary_chars: int = 600,
) -> Dict[str, Any]:
    """Deterministic extractive + rating-aware summary used as teacher/fallback."""
    considered = prepare_reviews(reviews, max_reviews, max_chars)
    ratings = [item["rating"] for item in considered]
    review_count = len(ratings)
    average_rating = round(sum(ratings) / review_count, 2) if ratings else 0.0

    if review_count == 0:
        return {
            "summary": "• No published reviews to summarize.",
            "bullets": 1,
            "reviewCount": 0,
            "averageRating": 0.0,
            "positiveRatio": 0.0,
        }

    candidates: List[Dict[str, Any]] = []
    seen_texts: set[str] = set()
    order = 0
    for item in considered:
        if item.get("text_excluded"):
            continue
        raw_comment = item.get("comment")
        if not raw_comment:
            continue
        safe_comment = redact_pii(raw_comment)
        for sentence in _split_sentences(safe_comment):
            if has_pii_placeholder(sentence):
                continue
            content = _content_set(sentence)
            if not content:
                continue
            key = sentence.lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            candidates.append(
                {
                    "text": sentence,
                    "rating": item["rating"],
                    "order": order,
                    "content": content,
                    "tokens": metric_tokens(sentence),
                }
            )
            order += 1

    if candidates:
        document_frequency: Dict[str, int] = {}
        for candidate in candidates:
            for token in candidate["content"]:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        total_docs = len(candidates)
        for candidate in candidates:
            weights = [
                math.log((1 + total_docs) / (1 + document_frequency.get(token, 1))) + 1.0
                for token in candidate["content"]
            ]
            base = sum(weights) / math.sqrt(max(1, len(candidate["tokens"])))
            emphasis = 1.0 + 0.15 * abs(candidate["rating"] - 3)
            candidate["score"] = round(base * emphasis, 6)

        ranked = sorted(candidates, key=lambda item: (-item["score"], item["order"]))

        def pick(pool: Sequence[Dict[str, Any]], selected: List[Dict[str, Any]], diverse: bool) -> Optional[Dict[str, Any]]:
            for candidate in pool:
                if any(candidate is chosen for chosen in selected):
                    continue
                if diverse and any(
                    _jaccard(candidate["content"], chosen["content"]) > DIVERSITY_THRESHOLD
                    for chosen in selected
                ):
                    continue
                return candidate
            return None

        selected: List[Dict[str, Any]] = []
        positive = [item for item in ranked if item["rating"] >= 4]
        critical = [item for item in ranked if item["rating"] <= 2]
        for pool in (positive, critical):
            if len(selected) >= max_bullets:
                break
            choice = pick(pool, selected, diverse=True)
            if choice is not None:
                selected.append(choice)
        for diverse in (True, False):
            for candidate in ranked:
                if len(selected) >= max_bullets:
                    break
                if candidate in selected:
                    continue
                if diverse and any(
                    _jaccard(candidate["content"], chosen["content"]) > DIVERSITY_THRESHOLD
                    for chosen in selected
                ):
                    continue
                selected.append(candidate)

        selected.sort(key=lambda item: (-item["score"], item["order"]))
        bullets: List[str] = []
        length = 0
        for item in selected[:max_bullets]:
            bullet = f"• {item['text']}"
            extra = len(bullet) + (1 if bullets else 0)
            if bullets and length + extra > max_summary_chars:
                continue
            if not bullets and len(bullet) > max_summary_chars:
                bullet = bullet[: max_summary_chars - 1].rstrip() + "…"
            bullets.append(bullet)
            length += len(bullet) + 1
        summary = "\n".join(bullets)
    else:
        count_word = "review" if review_count == 1 else "reviews"
        summary = (
            f"• {review_count} {count_word} received; ratings from "
            f"{min(ratings)} to {max(ratings)} out of 5."
        )

    positive_count = sum(1 for rating in ratings if rating >= 4)
    return {
        "summary": summary,
        "bullets": len([line for line in summary.splitlines() if line.strip()]),
        "reviewCount": review_count,
        "averageRating": average_rating,
        "positiveRatio": round(positive_count / review_count, 4),
    }


class ReviewSummarizer:
    def __init__(
        self,
        artifact_dir: Optional[str | Path] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or Settings.from_env(artifact_dir=Path(artifact_dir) if artifact_dir else None)
        self.artifact_dir = Path(self.settings.artifact_dir)
        self.model_version = self.settings.model_version
        self.backend = "hybrid-extractive"
        self.tokenizer = None
        self.model = None
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._load_model()

    def _load_model(self) -> None:
        tokenizer_path = self.artifact_dir / "tokenizer.json"
        checkpoint_path = self.artifact_dir / "seq2seq.pt"
        config_path = self.artifact_dir / "config.json"

        if not tokenizer_path.exists():
            self.load_error = "tokenizer artifact missing"
            return
        try:
            from .tokenizer import VocabTokenizer

            self.tokenizer = VocabTokenizer.load(tokenizer_path)
        except Exception as exc:  # pragma: no cover - defensive
            self.load_error = f"tokenizer load failed: {exc}"
            logger.warning("Could not load tokenizer: %s", exc)
            return

        if not checkpoint_path.exists():
            self.load_error = "checkpoint missing (extractive backend active)"
            return
        if not TORCH_AVAILABLE:
            self.load_error = "PyTorch not installed (extractive backend active)"
            return

        try:
            import torch

            artifact_config = {}
            if config_path.exists():
                artifact_config = json.loads(config_path.read_text(encoding="utf-8"))
            architecture = artifact_config.get("architecture", {})
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model = build_model(
                vocab_size=self.tokenizer.size,
                embed_dim=int(architecture.get("embed_dim", 48)),
                hidden_dim=int(architecture.get("hidden_dim", 72)),
                dropout=float(architecture.get("dropout", 0.1)),
            )
            state_dict = checkpoint.get("state_dict", checkpoint)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self.backend = "seq2seq"
            self.load_error = None
        except Exception as exc:  # pragma: no cover - depends on torch artifacts
            self.load_error = f"checkpoint load failed: {exc}"
            self.backend = "hybrid-extractive"
            self.model = None
            logger.warning("Could not load seq2seq checkpoint; using extractive backend: %s", exc)

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "ready": True,
            "modelVersion": self.model_version,
            "backend": self.backend,
            "torchAvailable": TORCH_AVAILABLE,
        }

    def _generate_seq2seq(self, model_input: str) -> Optional[str]:
        if self.model is None or self.tokenizer is None or not TORCH_AVAILABLE:
            return None
        try:
            import torch

            ids = self.tokenizer.encode(
                model_input,
                add_bos=False,
                add_eos=True,
                max_len=self.tokenizer.max_len,
            )
            if not ids:
                return None
            source = torch.tensor([ids], dtype=torch.long)
            with self._lock, torch.no_grad():
                generated = self.model.generate(
                    source,
                    bos_id=self.tokenizer.bos_id,
                    eos_id=self.tokenizer.eos_id,
                    max_len=72,
                )
            return self.tokenizer.detokenize(generated)
        except Exception as exc:  # pragma: no cover - torch path
            logger.warning("Seq2seq generation failed, falling back: %s", exc)
            return None

    @staticmethod
    def _format_seq2seq_output(text: str, max_bullets: int, max_summary_chars: int) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""
        raw_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        sentences: List[str] = []
        for line in raw_lines:
            line = _BULLET_PREFIX_RE.sub("", line).strip()
            if not line:
                continue
            sentences.extend(part.strip() for part in _SENTENCE_SPLIT_RE.split(line) if part.strip())
        bullets: List[str] = []
        for sentence in sentences:
            if len(sentence) < 4:
                continue
            if len(bullet_prefix := f"• {sentence}") > MAX_BULLET_CHARS:
                sentence = sentence[: MAX_BULLET_CHARS - 2].rsplit(" ", 1)[0]
            bullets.append(f"• {sentence}")
            if len(bullets) >= max_bullets:
                break
        summary = "\n".join(bullets)
        if len(summary) > max_summary_chars:
            clipped: List[str] = []
            size = 0
            for bullet in bullets:
                if clipped and size + len(bullet) + 1 > max_summary_chars:
                    break
                clipped.append(bullet[: max_summary_chars - 1])
                size += len(bullet) + 1
            summary = "\n".join(clipped)
        return summary

    def summarize(
        self,
        provider_id: str,
        provider_name: str,
        reviews: Sequence[Dict[str, Any]],
        *,
        max_reviews: Optional[int] = None,
        max_chars: Optional[int] = None,
        max_bullets: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not reviews:
            raise ValueError("At least one review is required")

        started = time.perf_counter()
        limit_reviews = int(max_reviews or self.settings.default_max_reviews)
        limit_chars = int(max_chars or self.settings.default_max_chars)
        limit_bullets = int(max_bullets or self.settings.default_max_bullets)
        considered = prepare_reviews(reviews, limit_reviews, limit_chars)
        if not considered:
            raise ValueError("No valid reviews with ratings 1-5 were provided")

        extractive = extractive_summary(
            provider_name,
            reviews,
            max_reviews=limit_reviews,
            max_chars=limit_chars,
            max_bullets=limit_bullets,
            max_summary_chars=self.settings.max_summary_chars,
        )
        summary = extractive["summary"]
        backend = "hybrid-extractive"

        if self.backend == "seq2seq" and self.model is not None:
            model_input = format_review_input(reviews, limit_reviews, limit_chars)
            generated = self._generate_seq2seq(model_input)
            candidate = self._format_seq2seq_output(
                generated or "",
                limit_bullets,
                self.settings.max_summary_chars,
            )
            source_text = source_for_grounding(provider_name, considered)
            if (
                candidate
                and not has_pii_placeholder(candidate)
                and len(candidate) <= self.settings.max_summary_chars
                and grounding_score(candidate, source_text) >= self.settings.min_grounding
            ):
                summary = candidate
                backend = "seq2seq"

        source_text = source_for_grounding(provider_name, considered)
        grounding = grounding_score(summary, source_text)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        bullets = len([line for line in summary.splitlines() if line.strip()])
        return {
            "providerId": provider_id,
            "summary": summary,
            "modelVersion": self.model_version,
            "source": "ai_model",
            "reviewCount": extractive["reviewCount"],
            "bullets": bullets,
            "grounded": grounding >= self.settings.min_grounding or extractive["summary"] == summary,
            "groundingScore": grounding,
            "averageRating": extractive["averageRating"],
            "positiveRatio": extractive["positiveRatio"],
            "backend": backend,
            "latencyMs": latency_ms,
        }
