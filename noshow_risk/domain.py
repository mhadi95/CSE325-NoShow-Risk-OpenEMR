"""Shared value types of the no-show risk module (rebuilt from the Assignment 3 report)."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field


class Band(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Source(str, enum.Enum):
    AI = "AI"
    RULE = "RULE"
    RULE_FALLBACK = "RULE_FALLBACK"


class PredictorError(Exception):
    """A provider could not give a usable answer."""


class PredictorTimeoutError(PredictorError):
    """A provider did not answer within the time limit."""


class FeatureError(ValueError):
    """A feature vector broke the schema."""


@dataclass(frozen=True)
class RiskResult:
    score: float
    low: float
    high: float
    confidence: float | None
    model_version: str
    source: Source
    latency_ms: float = 0.0
    factors: tuple[str, ...] = field(default_factory=tuple)

    def is_finite(self) -> bool:
        values = [self.score, self.low, self.high]
        if self.confidence is not None:
            values.append(self.confidence)
        return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


@dataclass(frozen=True)
class Settings:
    """Clinic policy kept in globals and edited on S6."""

    low_threshold: float = 0.20
    high_threshold: float = 0.45
    review_low: float = 0.35
    conf_threshold: float = 0.80
    timeout_ms: int = 800
    min_completed_visits: int = 3000
    retention_days: int = 90


def band_for(score: float, settings: Settings) -> Band:
    if score >= settings.high_threshold:
        return Band.HIGH
    if score >= settings.low_threshold:
        return Band.MEDIUM
    return Band.LOW
