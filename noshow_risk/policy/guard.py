"""RiskPolicyGuard: fixed rules that turn a score into a band and decide on review (FR-03)."""

from __future__ import annotations

from dataclasses import dataclass

from noshow_risk.domain import Band, RiskResult, Settings, Source, band_for


@dataclass(frozen=True)
class Decision:
    band: Band
    needs_review: bool
    reason: str


def decide(result: RiskResult, same_day: bool, settings: Settings) -> Decision:
    band = band_for(result.score, settings)
    if same_day:
        return Decision(band, False, "Same-day booking: no time to act")
    if band is Band.HIGH:
        return Decision(band, True, "High band")
    if result.source is Source.RULE_FALLBACK and band is Band.MEDIUM:
        return Decision(band, True, "AI unavailable, rule estimate")
    uncertain = result.confidence is not None and result.confidence < settings.conf_threshold
    if uncertain and settings.review_low <= result.score < settings.high_threshold:
        return Decision(band, True, f"Low confidence ({result.confidence:.2f})")
    return Decision(band, False, "")
