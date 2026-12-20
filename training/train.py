"""Train the rule weights (V0) and the bagged gradient-boosting model gb-1.0.0 (V1).

python -m training.train      (seed 42, pinned versions; same data split as A3 Table 03-14)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from noshow_risk.features.dataset import load_features, matrix, split
from noshow_risk.features.schema import FEATURE_ORDER, FeatureVector
from noshow_risk.predictors.rules import RULE_NAMES, rule_flags

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_BAGS = 20
PARAMS = dict(learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, max_iter=50)


def flags_matrix(df) -> np.ndarray:
    rows = []
    for rec in df[list(FEATURE_ORDER)].to_dict("records"):
        rows.append([rule_flags(FeatureVector(**{k: (float(v) if k == "prior_noshow_rate"
                                                     else int(v)) for k, v in rec.items()}))[n]
                     for n in RULE_NAMES])
    return np.array(rows, dtype=float)


def train_rules(train) -> dict:
    """All rule weights fitted together (fix of D-01)."""
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(flags_matrix(train), train["y"].to_numpy())
    return {"version": "rules-1.0.0", "intercept": round(float(lr.intercept_[0]), 3),
            "points": {n: round(float(w), 3) for n, w in zip(RULE_NAMES, lr.coef_[0])}}


def training_ranges(train) -> dict:
    ranges = {}
    for name in ("lead_days", "age", "booking_hour", "prior_appts", "prior_noshows"):
        col = train[name]
        ranges[name] = (float(col.quantile(0.001)), float(col.quantile(0.999)))
    return ranges


def train_model(train, val, version="gb-1.0.0", feature_fn=None):
    feature_fn = feature_fn or matrix
    x, y = feature_fn(train), train["y"].to_numpy()
    rng = np.random.default_rng(SEED)
    models = []
    for b in range(N_BAGS):
        idx = rng.integers(0, len(x), len(x))
        m = HistGradientBoostingClassifier(random_state=SEED + b, **PARAMS)
        m.fit(x[idx], y[idx])
        models.append(m)
    raw_val = np.mean([m.predict_proba(feature_fn(val))[:, 1] for m in models], axis=0)
    calibrator = LogisticRegression(C=1e6, max_iter=1000)  # Platt scaling on validation data
    calibrator.fit(raw_val.reshape(-1, 1), val["y"].to_numpy())
    return {"version": version, "models": models, "calibrator": calibrator,
            "ranges": training_ranges(train), "params": PARAMS, "n_bags": N_BAGS, "seed": SEED}


def main() -> None:
    df = load_features()
    train, val, test = split(df)
    print(f"rows {len(df)}  train {len(train)}  val {len(val)}  test {len(test)}  "
          f"no-show rate {df['y'].mean():.3f}")
    weights = train_rules(train)
    (ROOT / "config" / "rule_weights.json").write_text(json.dumps(weights, indent=2))
    print("rule weights", weights)
    bundle = train_model(train, val)
    joblib.dump(bundle, ROOT / "models" / "gb-1.0.0.joblib")
    print("saved models/gb-1.0.0.joblib; ranges", bundle["ranges"])


if __name__ == "__main__":
    sys.exit(main())
