"""Local provider: 20 bagged gradient-boosting models, calibrated.

Default model is gb-1.1.0 (fix of A3 error type E6). gb-1.0.0 can still be loaded with
LocalModelPredictor(MODEL_FILE_V1).

Confidence is the share of the 20 models that agree on the band. Outside the training
range the confidence is capped at 0.50 (fix of defect D-03).

gb-1.1.0 adds two changes against extrapolation:
  * history counts (prior_appts, prior_noshows) are clipped to the training range before
    scoring, both in training and here. The clip bounds are stored in the bundle under "clip".
    A gb-1.0.0 bundle has no "clip" key, so nothing is clipped for it.
  * the trees may not combine booking features (lead_days, same_day, weekday, booking_hour)
    with history features (see training/train_v2.py), so the same-day effect applies whatever
    the history is.
The D-03 out-of-range check still uses the original, unclipped vector.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np

from noshow_risk.domain import RiskResult, Settings, Source, band_for
from noshow_risk.features.schema import FEATURE_ORDER, FeatureVector

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_FILE = MODELS_DIR / "gb-1.1.0.joblib"
MODEL_FILE_V1 = MODELS_DIR / "gb-1.0.0.joblib"
OUT_OF_RANGE_CONFIDENCE = 0.50


def clip_features(x: np.ndarray, clip: dict[str, tuple[float, float]]) -> np.ndarray:
    """Clip the named columns of a FEATURE_ORDER matrix to [low, high]. Returns a copy."""
    x = np.array(x, dtype=float, copy=True)
    for name, (low, high) in clip.items():
        i = FEATURE_ORDER.index(name)
        x[:, i] = np.clip(x[:, i], low, high)
    return x


class LocalModelPredictor:
    name = "local"

    def __init__(self, path: Path = MODEL_FILE, settings: Settings | None = None) -> None:
        bundle = joblib.load(path)
        self.models = bundle["models"]
        self.calibrator = bundle["calibrator"]
        self.ranges: dict[str, tuple[float, float]] = bundle["ranges"]
        self.clip: dict[str, tuple[float, float]] = bundle.get("clip", {})  # empty for gb-1.0.0
        self.version = bundle["version"]
        self.settings = settings or Settings()

    def _calibrate(self, raw: np.ndarray) -> np.ndarray:
        return self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]

    def out_of_range(self, vector: FeatureVector) -> list[str]:
        """Checked on the original values, before clipping (D-03)."""
        return [name for name, (low, high) in self.ranges.items()
                if not low <= getattr(vector, name) <= high]

    def prepare(self, x: np.ndarray) -> np.ndarray:
        return clip_features(x, self.clip) if self.clip else np.asarray(x, dtype=float)

    def predict_many(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated score of the ensemble and calibrated score of each member."""
        x = self.prepare(x)
        raw = np.stack([m.predict_proba(x)[:, 1] for m in self.models])  # (20, n)
        member = self._calibrate(raw.ravel()).reshape(raw.shape)
        score = self._calibrate(raw.mean(axis=0))
        return score, member

    def predict(self, vector: FeatureVector) -> RiskResult:
        start = time.perf_counter()
        x = np.array([vector.as_list()])
        score, member = self.predict_many(x)
        score = float(score[0])
        members = member[:, 0]
        bands = [band_for(float(s), self.settings) for s in members]
        majority = max(set(bands), key=bands.count)
        confidence = bands.count(majority) / len(bands)
        if self.out_of_range(vector):
            confidence = min(confidence, OUT_OF_RANGE_CONFIDENCE)
        low, high = np.percentile(members, [10, 90])
        low, high = min(float(low), score), max(float(high), score)
        return RiskResult(score=score, low=low, high=high, confidence=round(confidence, 2),
                          model_version=self.version, source=Source.AI,
                          latency_ms=(time.perf_counter() - start) * 1000,
                          factors=_factors(vector))


def _factors(v: FeatureVector) -> tuple[str, ...]:
    out = []
    if v.prior_noshows:
        out.append(f"{v.prior_noshows} earlier no-show(s)")
    if v.lead_days >= 15:
        out.append(f"booked {v.lead_days} days ahead")
    if v.prior_appts == 0:
        out.append("no known history")
    return tuple(out)


assert FEATURE_ORDER  # feature order is fixed by the schema
