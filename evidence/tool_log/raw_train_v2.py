"""Train the bagged gradient-boosting model gb-1.1.0 (fix of A3 error type E6).

python -m training.train_v2      (seed 42, same data split as A3 Table 03-14)

The data split, seed, 20 bags, base parameters and Platt calibration are the same as in
gb-1.0.0 (training/train.py). There are two changes:
  1. prior_appts and prior_noshows are clipped to the training range (0.1-99.9 % quantiles)
     before fitting and scoring. The bounds go into the bundle as "clip".
  2. interaction constraints: booking features and history features are never put in the
     same tree branch, so the trees cannot learn the rare same-day x long-history combination.
gb-1.0.0 and the rule weights are not touched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from noshow_risk.features.dataset import load_features, matrix, split
from noshow_risk.features.schema import FEATURE_ORDER, FeatureVector
from noshow_risk.predictors.local import LocalModelPredictor, clip_features
from training.train import N_BAGS, PARAMS, SEED, training_ranges

ROOT = Path(__file__).resolve().parents[1]
VERSION = "gb-1.1.0"
OUT_FILE = ROOT / "models" / f"{VERSION}.joblib"
OLD_FILE = ROOT / "models" / "gb-1.0.0.joblib"

CLIPPED = ("prior_appts", "prior_noshows")
BOOKING = ("lead_days", "same_day", "weekday", "booking_hour")
HISTORY = ("prior_appts", "prior_noshows", "prior_noshow_rate")
PATIENT = ("age", "female")


def _idx(names) -> list[int]:
    return [FEATURE_ORDER.index(n) for n in names]


# Booking features may interact with patient features, and history features may interact
# with patient features, but booking features never interact with history features.
INTERACTIONS = [_idx(BOOKING + PATIENT), _idx(HISTORY + PATIENT)]
PARAMS_V2 = dict(PARAMS, interaction_cst=INTERACTIONS)  # needs scikit-learn >= 1.2


def clip_bounds(ranges: dict) -> dict:
    return {name: (0.0, ranges[name][1]) for name in CLIPPED}


def train_model_v2(train, val) -> dict:
    ranges = training_ranges(train)  # unclipped, used for the D-03 confidence cap
    clip = clip_bounds(ranges)

    def features(df) -> np.ndarray:
        return clip_features(matrix(df), clip)

    x, y = features(train), train["y"].to_numpy()
    rng = np.random.default_rng(SEED)
    models = []
    for b in range(N_BAGS):
        idx = rng.integers(0, len(x), len(x))
        m = HistGradientBoostingClassifier(random_state=SEED + b, **PARAMS_V2)
        m.fit(x[idx], y[idx])
        models.append(m)
    raw_val = np.mean([m.predict_proba(features(val))[:, 1] for m in models], axis=0)
    calibrator = LogisticRegression(C=1e6, max_iter=1000)  # Platt scaling on validation data
    calibrator.fit(raw_val.reshape(-1, 1), val["y"].to_numpy())
    return {"version": VERSION, "models": models, "calibrator": calibrator,
            "ranges": ranges, "clip": clip, "params": PARAMS_V2,
            "n_bags": N_BAGS, "seed": SEED}


def _report(path: Path, val) -> None:
    """Print validation AUC/Brier and the E6 example (same-day child, 15 visits, 10 no-shows)."""
    p = LocalModelPredictor(path)
    score, _ = p.predict_many(matrix(val))
    y = val["y"].to_numpy()
    example = FeatureVector(lead_days=0, same_day=1, age=8, female=0, weekday=2,
                            booking_hour=9, prior_appts=15, prior_noshows=10,
                            prior_noshow_rate=10 / 15)
    r = p.predict(example)
    print(f"{p.version}: val AUC {roc_auc_score(y, score):.3f}  "
          f"Brier {brier_score_loss(y, score):.4f}  "
          f"E6 example score {r.score:.3f} confidence {r.confidence}")


def main() -> None:
    df = load_features()
    train, val, test = split(df)
    print(f"rows {len(df)}  train {len(train)}  val {len(val)}  test {len(test)}")
    bundle = train_model_v2(train, val)
    joblib.dump(bundle, OUT_FILE)
    print(f"saved {OUT_FILE.relative_to(ROOT)}; clip {bundle['clip']}")
    if OLD_FILE.exists():
        _report(OLD_FILE, val)
    _report(OUT_FILE, val)


if __name__ == "__main__":
    sys.exit(main())
