"""Group B: business rules (REQ-03, REQ-04). TC-06 to TC-08, plus the FR-03 decision table."""

import math

import pytest

from noshow_risk.domain import Band, RiskResult, Settings, Source
from noshow_risk.features.schema import FeatureVector
from noshow_risk.policy.guard import decide
from noshow_risk.predictors.rules import RulePredictor
from noshow_risk.predictors.stub import StubPredictor
from tests.conftest import Clinic

V = FeatureVector(lead_days=20, same_day=0, age=43, female=0, weekday=0, booking_hour=21,
                  prior_appts=5, prior_noshows=2, prior_noshow_rate=0.4)


def test_tc06_same_vector_ten_times_identical(local_model):
    outputs = {(r.score, r.low, r.high, r.confidence) for r in (local_model.predict(V) for _ in range(10))}
    assert len(outputs) == 1


@pytest.mark.parametrize("bad", [1.7, -0.1, math.nan])
def test_tc07_rule_breaking_output_is_blocked(bad):
    clinic = Clinic(primary=StubPredictor(score=bad, low=0.0, high=1.0))
    clinic.book()
    kinds = [r["kind"] for r in clinic.db.query("SELECT kind FROM risk_audit ORDER BY id")]
    assert kinds[-3:] == ["REQUEST", "ERROR", "FALLBACK"]
    assert clinic.db.query("SELECT source FROM noshow_prediction")[0]["source"] == "RULE_FALLBACK"


def test_tc08_booking_without_ai(local_model):
    rules_clinic = Clinic(primary=RulePredictor())
    rules_clinic.book()
    assert rules_clinic.db.query("SELECT source FROM noshow_prediction")[0]["source"] == "RULE"
    off = Clinic(primary=local_model, enabled=False)
    eid = off.book()
    assert eid and not off.db.query("SELECT * FROM noshow_prediction")


def r(score, conf=0.9, source=Source.AI):
    return RiskResult(score, score, score, conf, "gb-1.0.0", source)


@pytest.mark.parametrize("result,same_day,band,review", [
    (r(0.10), False, Band.LOW, False),
    (r(0.30), False, Band.MEDIUM, False),
    (r(0.50), False, Band.HIGH, True),
    (r(0.50), True, Band.HIGH, False),
    (r(0.41, 0.75), False, Band.MEDIUM, True),
    (r(0.41, 0.85), False, Band.MEDIUM, False),
    (r(0.25, 0.50), False, Band.MEDIUM, False),
    (r(0.30, None, Source.RULE_FALLBACK), False, Band.MEDIUM, True),
    (r(0.10, None, Source.RULE_FALLBACK), False, Band.LOW, False),
    (r(0.60, None, Source.RULE_FALLBACK), False, Band.HIGH, True),
    (r(0.20), False, Band.MEDIUM, False),
    (r(0.45), False, Band.HIGH, True),
])
def test_fr03_decision_table(result, same_day, band, review):
    d = decide(result, same_day, Settings())
    assert (d.band, d.needs_review) == (band, review)


def test_every_rule_raises_the_score_except_age_60():
    w = RulePredictor().weights["points"]
    assert w["any_prior_noshow"] > 0 and w["lead_8_30"] > 0 and w["two_plus_prior_noshows"] > 0
