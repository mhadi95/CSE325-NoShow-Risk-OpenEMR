"""Fallback wrapper: validate the provider's answer, otherwise use the rule score (FR-05)."""

from __future__ import annotations

import enum
from dataclasses import dataclass

from noshow_risk.domain import PredictorError, PredictorTimeoutError, RiskResult, Source
from noshow_risk.features.schema import FeatureVector


class AuditType(str, enum.Enum):
    REQUEST = "REQUEST"
    SUCCESS = "SUCCESS"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    FALLBACK = "FALLBACK"


@dataclass(frozen=True)
class AuditEvent:
    kind: AuditType
    provider: str
    latency_ms: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class ScoringOutcome:
    result: RiskResult | None
    trail: tuple[AuditEvent, ...]

    @property
    def used_fallback(self) -> bool:
        return any(e.kind is AuditType.FALLBACK for e in self.trail)


def validate_result(result: RiskResult, approved: set[str]) -> None:
    if not isinstance(result, RiskResult) or not result.is_finite():
        raise PredictorError("non-finite or malformed result")
    if not 0.0 <= result.score <= 1.0 or not 0.0 <= result.low <= 1.0 \
            or not 0.0 <= result.high <= 1.0:
        raise PredictorError("score outside [0, 1]")
    if not result.low <= result.score <= result.high:
        raise PredictorError("score outside its own range")
    if result.confidence is not None and not 0.0 <= result.confidence <= 1.0:
        raise PredictorError("confidence outside [0, 1]")
    if result.model_version not in approved:
        raise PredictorError(f"model version {result.model_version} not approved")


class FallbackPredictor:
    def __init__(self, primary, fallback, approved_versions) -> None:
        self.primary, self.fallback = primary, fallback
        self._approved = approved_versions

    def approved_versions(self) -> set[str]:
        value = self._approved() if callable(self._approved) else self._approved
        return set(value)

    def score(self, vector: FeatureVector) -> ScoringOutcome:
        name = getattr(self.primary, "name", "primary")
        trail = [AuditEvent(AuditType.REQUEST, name)]
        try:
            result = self.primary.predict(vector)
            validate_result(result, self.approved_versions())
            trail.append(AuditEvent(AuditType.SUCCESS, name, result.latency_ms))
            return ScoringOutcome(result, tuple(trail))
        except PredictorTimeoutError as error:
            trail.append(AuditEvent(AuditType.TIMEOUT, name, detail=str(error)))
        except PredictorError as error:
            trail.append(AuditEvent(AuditType.ERROR, name, detail=str(error)))
        except Exception as error:  # noqa: BLE001  advisory path must not break booking
            trail.append(AuditEvent(AuditType.ERROR, name, detail=type(error).__name__))
        try:
            result = self.fallback.predict(vector, source=Source.RULE_FALLBACK)
        except Exception as error:  # noqa: BLE001  both methods failed
            trail.append(AuditEvent(AuditType.ERROR, "rules", detail=type(error).__name__))
            return ScoringOutcome(None, tuple(trail))
        trail.append(AuditEvent(AuditType.FALLBACK, "rules", result.latency_ms))
        return ScoringOutcome(result, tuple(trail))
