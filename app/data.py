"""Dataset loading, cleaning, PII filtering and deterministic provider splits."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .pii import detect_pii, redact_pii

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")


@dataclass
class ReviewRecord:
    provider_id: str
    provider_name: str
    review_id: str
    rating: int
    comment: Optional[str]
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "review_id": self.review_id,
            "rating": self.rating,
            "comment": self.comment,
            "created_at": self.created_at,
        }


@dataclass
class ProviderGroup:
    provider_id: str
    provider_name: str
    reviews: List[ReviewRecord] = field(default_factory=list)

    def to_summary_reviews(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": review.review_id,
                "rating": review.rating,
                "comment": review.comment,
            }
            for review in self.reviews
        ]


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _CONTROL_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def read_records(path: str | Path) -> List[Dict[str, Any]]:
    """Read reviews from JSONL or JSON (list or `{ "reviews": [...] }`)."""
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, dict):
            payload = payload.get("reviews", [])
        if not isinstance(payload, list):
            raise ValueError("JSON dataset must be a list or contain a `reviews` list")
        return [item for item in payload if isinstance(item, dict)]

    records: List[Dict[str, Any]] = []
    for line_number, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number} is not a JSON object")
        records.append(item)
    return records


def clean_records(
    raw_records: Iterable[Dict[str, Any]],
    *,
    drop_pii: bool = True,
    min_chars: int = 8,
) -> Tuple[List[ReviewRecord], Dict[str, int]]:
    """Normalize records, filter/drop PII and deduplicate by review id."""
    stats: Dict[str, int] = Counter()
    cleaned: List[ReviewRecord] = []
    seen_ids: set[str] = set()

    for index, raw in enumerate(raw_records):
        stats["input"] += 1
        provider_id = str(raw.get("provider_id", "")).strip()
        if not provider_id:
            stats["dropped_missing_provider"] += 1
            continue

        try:
            rating = int(raw.get("rating"))
        except (TypeError, ValueError):
            stats["dropped_invalid_rating"] += 1
            continue
        if isinstance(raw.get("rating"), bool) or rating < 1 or rating > 5:
            stats["dropped_invalid_rating"] += 1
            continue

        provider_name = clean_text(str(raw.get("provider_name") or "Provider"))
        created_at = str(raw.get("created_at") or "")
        raw_comment = raw.get("comment")
        comment: Optional[str]
        if raw_comment is None:
            comment = None
        elif not isinstance(raw_comment, str):
            stats["dropped_invalid_comment"] += 1
            continue
        else:
            normalized = clean_text(raw_comment)
            if not normalized:
                comment = None
            else:
                pii_kinds = detect_pii(normalized)
                if pii_kinds:
                    stats["pii_detected"] += 1
                    if drop_pii:
                        stats["dropped_pii"] += 1
                        continue
                    normalized = clean_text(redact_pii(normalized))
                if len(normalized) < min_chars:
                    stats["short_comment_cleared"] += 1
                    comment = None
                else:
                    comment = normalized

        review_id = str(raw.get("review_id") or raw.get("id") or "").strip()
        if not review_id:
            digest = hashlib.sha256(
                f"{provider_id}:{created_at}:{rating}:{comment or ''}".encode("utf-8")
            ).hexdigest()[:16]
            review_id = f"r-{digest}"

        dedupe_key = f"{provider_id}:{review_id}"
        if dedupe_key in seen_ids:
            stats["dropped_duplicate"] += 1
            continue
        seen_ids.add(dedupe_key)

        cleaned.append(
            ReviewRecord(
                provider_id=provider_id,
                provider_name=provider_name,
                review_id=review_id,
                rating=rating,
                comment=comment,
                created_at=created_at or f"0000-00-00T00:00:{index:05d}",
            )
        )

    stats["kept"] = len(cleaned)
    return cleaned, dict(stats)


def group_reviews(records: Iterable[ReviewRecord]) -> List[ProviderGroup]:
    """Group by provider, newest-first, with stable provider ordering."""
    grouped: Dict[str, ProviderGroup] = {}
    for record in records:
        group = grouped.get(record.provider_id)
        if group is None:
            group = ProviderGroup(
                provider_id=record.provider_id,
                provider_name=record.provider_name,
            )
            grouped[record.provider_id] = group
        elif (
            not group.provider_name
            or group.provider_name == "Provider"
        ) and record.provider_name:
            group.provider_name = record.provider_name
        group.reviews.append(record)

    groups: List[ProviderGroup] = []
    for provider_id in sorted(grouped):
        group = grouped[provider_id]
        group.reviews.sort(key=lambda review: (review.created_at, review.review_id), reverse=True)
        groups.append(group)
    return groups


def load_dataset(
    path: str | Path,
    *,
    drop_pii: bool = True,
) -> Tuple[List[ProviderGroup], Dict[str, int]]:
    raw = read_records(path)
    records, stats = clean_records(raw, drop_pii=drop_pii)
    return group_reviews(records), stats


def split_groups(
    groups: List[ProviderGroup],
    eval_ratio: float = 0.25,
) -> Tuple[List[ProviderGroup], List[ProviderGroup]]:
    """Deterministic hash split by provider id so reviews never leak across splits."""
    if not groups:
        return [], []
    ordered = sorted(groups, key=lambda group: group.provider_id)
    eval_groups: List[ProviderGroup] = []
    train_groups: List[ProviderGroup] = []
    modulus = max(2, round(1 / max(0.05, min(eval_ratio, 0.9))))
    for group in ordered:
        digest = hashlib.sha256(group.provider_id.encode("utf-8")).digest()
        if digest[0] % modulus == 0:
            eval_groups.append(group)
        else:
            train_groups.append(group)
    if not eval_groups:
        eval_groups = [ordered[-1]]
        train_groups = ordered[:-1]
    if not train_groups:
        train_groups = [ordered[0]]
        eval_groups = ordered[1:] or [ordered[0]]
    return train_groups, eval_groups


def dataset_fingerprint(records: Iterable[ReviewRecord]) -> str:
    canonical = "\n".join(
        json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True)
        for record in sorted(
            records,
            key=lambda item: (item.provider_id, item.review_id, item.rating),
        )
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
