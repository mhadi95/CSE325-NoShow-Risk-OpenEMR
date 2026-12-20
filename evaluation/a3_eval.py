"""A3 evaluation harness (TC-38, TC-39): R2 and the AI model on the fixed test period.

python -m evaluation.a3_eval [--model models/gb-1.0.0.joblib] [--out evaluation/a3_results.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from noshow_risk.features.dataset import load_features, split
from noshow_risk.predictors.local import LocalModelPredictor
from noshow_risk.predictors.rules import RulePredictor, load_weights
from training.train import flags_matrix

ROOT = Path(__file__).resolve().parents[1]


def rule_scores(df) -> np.ndarray:
    w = load_weights()
    z = w["intercept"] + flags_matrix(df) @ np.array(list(w["points"].values()))
    return 1 / (1 + np.exp(-z))


def found_at(y, s, share=0.20) -> int:
    k = int(round(len(y) * share))
    order = np.argsort(-s, kind="stable")[:k]
    return int(y[order].sum())


def metrics(y, s) -> dict:
    return {"roc_auc": round(roc_auc_score(y, s), 4), "pr_auc": round(average_precision_score(y, s), 4),
            "brier": round(brier_score_loss(y, s), 4), "found_at_20": found_at(y, s)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "gb-1.0.0.joblib"))
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "a3_results.json"))
    args = ap.parse_args()
    _, _, test = split(load_features())
    y = test["y"].to_numpy()
    model = LocalModelPredictor(Path(args.model))
    from noshow_risk.features.dataset import matrix
    s_ai = model.predict_many(model.transform(test) if hasattr(model, "transform")
                              else matrix(test))[0]
    s_r2 = rule_scores(test)
    out = {"rows": int(len(test)), "R2": metrics(y, s_r2), "AI": metrics(y, s_ai),
           "model_version": model.version}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
