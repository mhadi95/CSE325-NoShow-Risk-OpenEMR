"""RiskPredictor port: every provider implements one method."""

from __future__ import annotations

from typing import Protocol

from noshow_risk.domain import RiskResult
from noshow_risk.features.schema import FeatureVector


class RiskPredictor(Protocol):
    name: str

    def predict(self, vector: FeatureVector) -> RiskResult: ...
