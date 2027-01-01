"""Request validation for the `/summarize` contract."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .config import Settings


class RequestValidationError(Exception):
    def __init__(self, message: str, code: str = "VALIDATION_FAILED", status: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def _optional_int(payload: Dict[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    value = payload.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestValidationError(f"`{key}` must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise RequestValidationError(f"`{key}` must be an integer")
    number = int(value)
    if not minimum <= number <= maximum:
        raise RequestValidationError(f"`{key}` must be between {minimum} and {maximum}")
    return number


def validate_summarize_payload(payload: Any, settings: Settings) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise RequestValidationError("Request body must be a JSON object", "VALIDATION_FAILED", 400)

    provider_id = payload.get("providerId", "")
    if provider_id is None:
        provider_id = ""
    if not isinstance(provider_id, (str, int)) or isinstance(provider_id, bool):
        raise RequestValidationError("`providerId` must be a string")
    provider_id = str(provider_id).strip()
    if len(provider_id) > 128:
        raise RequestValidationError("`providerId` is too long")

    provider_name = payload.get("providerName", "")
    if provider_name is None:
        provider_name = ""
    if not isinstance(provider_name, str):
        raise RequestValidationError("`providerName` must be a string")
    provider_name = " ".join(provider_name.split())[:200]

    raw_reviews = payload.get("reviews")
    if not isinstance(raw_reviews, list):
        raise RequestValidationError("`reviews` must be an array")
    if len(raw_reviews) == 0:
        raise RequestValidationError(
            "At least one published review is required",
            "NO_REVIEWS",
            422,
        )
    if len(raw_reviews) > settings.hard_max_reviews:
        raise RequestValidationError(
            f"At most {settings.hard_max_reviews} reviews may be summarized at once",
            "TOO_MANY_REVIEWS",
            422,
        )

    reviews: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_reviews):
        if not isinstance(raw, dict):
            raise RequestValidationError(f"`reviews[{index}]` must be an object")
        raw_rating = raw.get("rating")
        if isinstance(raw_rating, bool) or not isinstance(raw_rating, (int, float)):
            raise RequestValidationError(f"`reviews[{index}].rating` must be a number from 1 to 5")
        if isinstance(raw_rating, float) and not raw_rating.is_integer():
            raise RequestValidationError(f"`reviews[{index}].rating` must be an integer from 1 to 5")
        rating = int(raw_rating)
        if not 1 <= rating <= 5:
            raise RequestValidationError(f"`reviews[{index}].rating` must be between 1 and 5")

        comment = raw.get("comment")
        if comment is not None and not isinstance(comment, str):
            raise RequestValidationError(f"`reviews[{index}].comment` must be a string or null")
        if isinstance(comment, str) and len(comment) > 5000:
            raise RequestValidationError(
                f"`reviews[{index}].comment` exceeds 5000 characters"
            )

        review_id = raw.get("id", "")
        if review_id is None:
            review_id = ""
        if not isinstance(review_id, (str, int)) or isinstance(review_id, bool):
            raise RequestValidationError(f"`reviews[{index}].id` must be a string")
        review_id = str(review_id)
        if len(review_id) > 128:
            raise RequestValidationError(f"`reviews[{index}].id` is too long")

        reviews.append(
            {
                "id": review_id,
                "rating": rating,
                "comment": comment,
            }
        )

    max_reviews = _optional_int(
        payload,
        "maxReviews",
        settings.default_max_reviews,
        1,
        100,
    )
    max_chars = _optional_int(
        payload,
        "maxChars",
        settings.default_max_chars,
        200,
        settings.hard_max_chars,
    )
    max_bullets = _optional_int(
        payload,
        "maxBullets",
        settings.default_max_bullets,
        2,
        5,
    )

    total_comment_chars = sum(len(item["comment"] or "") for item in reviews)
    if total_comment_chars > 200_000:
        raise RequestValidationError(
            "Combined review text is too large",
            "PAYLOAD_TOO_LARGE",
            413,
        )

    return {
        "providerId": provider_id,
        "providerName": provider_name,
        "reviews": reviews,
        "maxReviews": max_reviews,
        "maxChars": max_chars,
        "maxBullets": max_bullets,
    }
