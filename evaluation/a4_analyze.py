"""Combine the per-version CSV files into evaluation/a4_results.csv and compute the Q3 figures.

python -m evaluation.a4_analyze     -> evaluation/a4_results.csv, evaluation/a4_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    parts = [pd.read_csv(HERE / f"out_{v}.csv") for v in ("V0", "V1", "V2")]
    calls = [pd.read_csv(HERE / f"out_{v}_calls.csv") for v in ("V0", "V1", "V2")]
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(HERE / "a4_results.csv", index=False)
    allcalls = pd.concat(calls, ignore_index=True)
    allcalls.to_csv(HERE / "a4_calls.csv", index=False)
    summary = {}
    for v, g in res.groupby("version"):
        s = {}
        for run, gr in g.groupby("run"):
            s[f"run{run}_pass"] = int((gr["result"] == "Pass").sum())
        r1 = g[g["run"] == 1]
        s["by_kind"] = {k: f"{int((x['result'] == 'Pass').sum())}/{len(x)}"
                        for k, x in r1.groupby("kind", sort=False)}
        s["mae"] = round(float(r1["abs_error"].mean()), 4)
        s["rare_difficult_pass"] = int((r1[r1["kind"] != "common"]["result"] == "Pass").sum())
        piv = g.pivot(index="test_case", columns="run", values="result")
        s["consistent_cases"] = int((piv.nunique(axis=1) == 1).sum())
        c1 = allcalls[(allcalls["version"] == v) & (allcalls["run"] == 1)]
        s["median_ms"] = round(float(c1["response_ms"].median()), 2)
        s["slowest_ms"] = round(float(c1["response_ms"].max()), 2)
        s["mean_ms"] = round(float(c1["response_ms"].mean()), 2)
        s["fallback_calls"] = int(c1["fallback"].sum())
        s["fallback_cases"] = int((r1["fallback_calls"] > 0).sum())
        s["calls_run1"] = int(len(c1))
        summary[v] = s
    r1 = res[res["run"] == 1].pivot(index="test_case", columns="version", values="result")
    for other in ("V0", "V1"):
        summary[f"V2_vs_{other}"] = {
            "both_pass": int(((r1["V2"] == "Pass") & (r1[other] == "Pass")).sum()),
            "V2_pass_other_fail": int(((r1["V2"] == "Pass") & (r1[other] == "Fail")).sum()),
            "V2_fail_other_pass": int(((r1["V2"] == "Fail") & (r1[other] == "Pass")).sum()),
            "both_fail": int(((r1["V2"] == "Fail") & (r1[other] == "Fail")).sum()),
        }
    (HERE / "a4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    wide = res[res["run"] == 1].pivot(index="test_case", columns="version",
                                      values=["predicted_mean", "result"])
    obs = res[(res["run"] == 1) & (res["version"] == "V0")].set_index("test_case")[
        ["kind", "cohort_size", "observed_rate", "limit"]]
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    print(obs.join(wide).to_string())


if __name__ == "__main__":
    main()
