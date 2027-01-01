"""Runtime configuration for the review summarizer service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT_DIR = BASE_DIR / "artifacts"


@dataclass(frozen=True)
class Settings:
    model_version: str
    artifact_dir: Path
    api_key: str
    host: str
    port: int
    default_max_reviews: int
    hard_max_reviews: int
    default_max_chars: int
    hard_max_chars: int
    default_max_bullets: int
    max_summary_chars: int
    min_grounding: float

    @classmethod
    def from_env(
        cls,
        artifact_dir: Optional[Path] = None,
        api_key: Optional[str] = None,
    ) -> "Settings":
        def env_int(name: str, fallback: int) -> int:
            raw = os.getenv(name, "").strip()
            if not raw:
                return fallback
            try:
                return int(raw)
            except ValueError:
                return fallback

        def env_float(name: str, fallback: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return fallback
            try:
                return float(raw)
            except ValueError:
                return fallback

        resolved_api_key = os.getenv("AI_MODEL_API_KEY", "") if api_key is None else api_key
        return cls(
            model_version=os.getenv("AI_MODEL_VERSION", "sbrev-hybrid-v1").strip()
            or "sbrev-hybrid-v1",
            artifact_dir=Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR,
            api_key=resolved_api_key.strip(),
            host=os.getenv("HOST", "0.0.0.0"),
            port=env_int("PORT", 8000),
            default_max_reviews=40,
            hard_max_reviews=200,
            default_max_chars=3000,
            hard_max_chars=6000,
            default_max_bullets=4,
            max_summary_chars=600,
            min_grounding=0.85,
        )
