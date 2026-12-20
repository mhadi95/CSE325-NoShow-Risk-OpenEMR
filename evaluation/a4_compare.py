"""Run one version on the Assignment 4 test set and write results to CSV.

python -m evaluation.a4_compare --version V0 --runs 1 --out evaluation/out_V0.csv
python -m evaluation.a4_compare --version V1 --runs 3 --out ...   (run inside the a3-final checkout)
python -m evaluation.a4_compare --version V2 --runs 3 --out ...   (run inside the a4-final checkout)

V0 = rule points score only. V1/V2 = the local model behind FallbackPredictor (rules as fallback),
i.e. exactly the path a booking takes.
"""

from __future__ import annotations

import argparse
import csv
import math
import time

import numpy as np

from evaluation.test_set import CASES, SAMPLE_PER_CASE, SEED
from noshow_risk.features.dataset import load_features, split
from noshow_risk.features.schema import FEATURE_ORDER, FeatureVector
from noshow_risk.predictors.fallback import FallbackPredictor
from noshow_risk.predictors.rules import RulePredictor


def make_version(version: str):
    if version == "V0":
        rules = RulePredictor()
        return lambda v: (rules.predict(v), False)
    from noshow_risk.predictors.local import LocalModelPredictor
    model = LocalModelPredictor()
    scorer = FallbackPredictor(model, RulePredictor(), {model.version})

    def run(v):
        outcome = scorer.score(v)
        return outcome.result, outcome.used_fallback
    return run


def to_vector(rec) -> FeatureVector:
    return FeatureVector(**{k: (float(rec[k]) if k == "prior_noshow_rate" else int(rec[k]))
                            for k in FEATURE_ORDER})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=["V0", "V1", "V2"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _, _, test = split(load_features())
    predict = make_version(args.version)
    case_rows, call_rows = [], []
    for run in range(1, args.runs + 1):
        for case_id, kind, desc, query in CASES:
            cohort = test.query(query)
            n, observed = len(cohort), float(cohort["y"].mean())
            sample = cohort.sample(min(SAMPLE_PER_CASE, n), random_state=SEED)
            scores, times, fallbacks, versions = [], [], 0, set()
            for rec in sample.to_dict("records"):
                vec = to_vector(rec)
                t = time.perf_counter()
                result, used_fallback = predict(vec)
                ms = (time.perf_counter() - t) * 1000
                scores.append(result.score)
                times.append(ms)
                fallbacks += int(used_fallback)
                versions.add(result.model_version)
                call_rows.append([case_id, args.version, run, rec["AppointmentID"],
                                  round(result.score, 4), result.source.value,
                                  result.model_version, round(ms, 2), int(used_fallback)])
            predicted = float(np.mean(scores))
            limit = max(0.05, 1.96 * math.sqrt(observed * (1 - observed) / n))
            error = abs(predicted - observed)
            case_rows.append([case_id, kind, desc, args.version, run, n, round(observed, 4),
                              round(predicted, 4), round(error, 4), round(limit, 4),
                              "Pass" if error <= limit else "Fail",
                              round(float(np.median(times)), 2), round(max(times), 2),
                              fallbacks, "|".join(sorted(versions))])
        print(f"{args.version} run {run} done")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_case", "kind", "description", "version", "run", "cohort_size",
                    "observed_rate", "predicted_mean", "abs_error", "limit", "result",
                    "median_ms", "slowest_ms", "fallback_calls", "model_version"])
        w.writerows(case_rows)
    with open(args.out.replace(".csv", "_calls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_case", "version", "run", "appointment_id", "score", "source",
                    "model_version", "response_ms", "fallback"])
        w.writerows(call_rows)


if __name__ == "__main__":
    main()
