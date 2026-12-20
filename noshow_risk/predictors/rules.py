"""R2 points score: the traditional method (V0) and the fallback of the AI providers.

Weights are fitted together on training data only (fix of defect D-01) and stored in
config/rule_weights.json, so the rule itself is fixed and readable.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from noshow_risk.domain import RiskResult, Source
from noshow_risk.features.schema import FeatureVector

WEIGHTS = Path(__file__).resolve().parents[2] / "config" / "rule_weights.json"
RULE_NAMES = (
    "lead_1_7", "lead_8_30", "lead_31_plus", "any_prior_noshow",
    "two_plus_prior_noshows", "no_known_history", "age_under_18", "age_18_39", "age_60_plus",
    "saturday",
)


def rule_flags(v: FeatureVector) -> dict[str, int]:
    """The fixed rules. Each is 0 or 1; same-day bookings carry no lead points."""
    return {
        "lead_1_7": int(1 <= v.lead_days <= 7),
        "lead_8_30": int(8 <= v.lead_days <= 30),
        "lead_31_plus": int(v.lead_days >= 31),
        "any_prior_noshow": int(v.prior_noshows >= 1),
        "two_plus_prior_noshows": int(v.prior_noshows >= 2),
        "no_known_history": int(v.prior_appts == 0),
        "age_under_18": int(v.age < 18),
        "age_18_39": int(18 <= v.age < 40),
        "age_60_plus": int(v.age >= 60),
        "saturday": int(v.weekday == 5),
    }


def load_weights(path: Path = WEIGHTS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class RulePredictor:
    """Points score turned into a probability with the logistic function."""

    name = "rules"

    def __init__(self, weights: dict | None = None) -> None:
        self.weights = weights or load_weights()
        self.version = self.weights.get("version", "rules-1.0.0")

    def raw_score(self, v: FeatureVector) -> float:
        flags = rule_flags(v)
        z = self.weights["intercept"] + sum(self.weights["points"][k] * flags[k] for k in flags)
        return 1.0 / (1.0 + math.exp(-z))

    def predict(self, vector: FeatureVector, source: Source = Source.RULE) -> RiskResult:
        start = time.perf_counter()
        score = self.raw_score(vector)
        flags = rule_flags(vector)
        factors = tuple(k for k, on in flags.items() if on and self.weights["points"][k] > 0)
        return RiskResult(score=score, low=score, high=score, confidence=None,
                          model_version=self.version, source=source,
                          latency_ms=(time.perf_counter() - start) * 1000, factors=factors)
