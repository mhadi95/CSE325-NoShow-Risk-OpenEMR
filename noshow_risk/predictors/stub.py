"""Stub provider for tests: returns a fixed or scripted answer, or raises."""

from __future__ import annotations

import time

from noshow_risk.domain import PredictorTimeoutError, RiskResult, Source
from noshow_risk.features.schema import FeatureVector


class StubPredictor:
    name = "stub"

    def __init__(self, score=0.30, confidence=0.90, low=None, high=None,
                 version="stub-1.0.0", error: Exception | None = None, delay_s: float = 0.0):
        self.score, self.confidence = score, confidence
        self.low = score if low is None else low
        self.high = score if high is None else high
        self.version, self.error, self.delay_s = version, error, delay_s
        self.calls = 0

    def predict(self, vector: FeatureVector) -> RiskResult:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
            raise PredictorTimeoutError(f"stub slept {self.delay_s}s")
        if self.error is not None:
            raise self.error
        return RiskResult(score=self.score, low=self.low, high=self.high,
                          confidence=self.confidence, model_version=self.version,
                          source=Source.AI, latency_ms=0.1)
