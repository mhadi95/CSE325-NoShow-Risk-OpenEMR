# Assignment 4: pass rule and acceptance criteria (written before any run)

## Type of module
The module predicts a number: the probability that an appointment will be missed.
The bands (Low < 0.20, Medium, High >= 0.45) are fixed probability thresholds, so the number
must be right in absolute terms, not only in ranking.

## One test case
A test case is a cohort of appointments from the test period (evaluation/test_set.py).
40 appointments are drawn from the cohort (seed 42, the same 40 for V0, V1 and V2) and scored
one call at a time through the real scoring path (FallbackPredictor -> provider, rule fallback).

* Predicted value = mean score of the 40 calls.
* Correct value = observed no-show rate of the whole cohort (real outcomes).
* Error = |predicted - correct|.

**Pass rule:** the case passes when error <= limit, where
limit = max(0.05, 1.96 * sqrt(p * (1 - p) / n)), p = observed rate, n = cohort size.

Reason: 0.05 (5 percentage points) is a quarter of the Medium band width (0.20 to 0.45), so an
error inside it rarely moves a typical cohort to another band. For small cohorts the observed
rate itself is uncertain; the second term widens the limit to the 95% sampling interval so that
a correct model is not failed by noise in the answer key.

Measures: pass rate (all, common, rare, difficult), mean absolute error (MAE).

## Acceptance criteria for V2
| Criterion | Minimum | Reason |
|---|---|---|
| Quality | Pass rate >= 80% (24 of 30) and MAE <= 0.040, and not below V1 | Most cohorts must be estimated within a quarter band; V2 must not undo what V1 does well |
| Rare and difficult cases | Pass rate in rare + difficult not lower than V0 | A3 found the AI weakest on rare groups (age 60+); the AI must not be worse than the rules there |
| Consistency | Same pass/fail in all 3 runs for >= 29 of 30 cases | The model has no random step at prediction; one borderline case is tolerated |
| Response time | Median <= 300 ms per call and slowest <= 800 ms | 800 ms is the NFR-01 limit; the median leaves room for the HTTP hop and a busy server |

Run 1 is used for all figures unless stated otherwise.
