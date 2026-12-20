"""Assignment 4 new tests for the changed code (model gb-1.1.0). TC-40 to TC-45."""

import time

import numpy as np
import pytest

from noshow_risk.domain import FeatureError, PredictorError
from noshow_risk.features.schema import FeatureVector
from noshow_risk.predictors.fallback import FallbackPredictor
from noshow_risk.predictors.http import HttpPredictor
from noshow_risk.predictors.local import MODEL_FILE_V1, LocalModelPredictor, clip_features
from noshow_risk.predictors.rules import RulePredictor
from tests.conftest import Clinic
from tests.test_c_adapter import TOKEN, fake_server

BASE = dict(lead_days=10, same_day=0, age=40, female=1, weekday=1, booking_hour=10,
            prior_appts=18, prior_noshows=2, prior_noshow_rate=round(2 / 18, 4))


@pytest.fixture(scope="module")
def v2():
    return LocalModelPredictor()


def vec(**kw) -> FeatureVector:
    return FeatureVector(**dict(BASE, **kw))


def test_tc40_boundary_of_the_clip(v2):
    """Boundary value: 18 visits is the last value inside the training range."""
    assert v2.version == "gb-1.1.0"
    high = v2.clip["prior_appts"][1]
    assert 18 <= high < 19
    at, above, far = (v2.predict(vec(prior_appts=n, prior_noshow_rate=round(2 / n, 4)))
                      for n in (18, 19, 400))
    # same rate is not kept on purpose; only the count is clipped, so compare with equal rate
    same_rate = [v2.predict(vec(prior_appts=n, prior_noshows=2, prior_noshow_rate=0.1)).score
                 for n in (18, 19, 400)]
    assert same_rate[0] == same_rate[1] == same_rate[2]
    assert "prior_appts" not in v2.out_of_range(vec(prior_appts=18))
    assert above.confidence <= 0.50 and far.confidence <= 0.50
    assert at.score > 0


def test_tc41_invalid_input_never_reaches_the_model(v2):
    calls = {"n": 0}
    real = v2.predict_many

    def counting(x):
        calls["n"] += 1
        return real(x)
    v2.predict_many = counting
    try:
        for bad in (dict(prior_appts=401), dict(prior_noshows=19), dict(prior_appts=-1),
                    dict(prior_appts=18.5)):
            with pytest.raises(FeatureError):
                vec(**bad)
        with pytest.raises(ValueError):
            clip_features(np.zeros((1, 9)), {"phone": (0, 1)})
    finally:
        v2.predict_many = real
    assert calls["n"] == 0


def test_tc42_malformed_model_output_uses_fallback(v2):
    """Wrong AI output: the calibrator returns NaN and then 1.7."""
    for bad in (np.nan, 1.7):
        model = LocalModelPredictor()
        model._calibrate = lambda raw, b=bad: np.full(raw.shape, b)
        outcome = FallbackPredictor(model, RulePredictor(), {"gb-1.1.0"}).score(vec())
        assert outcome.used_fallback and outcome.result.source.value == "RULE_FALLBACK"
        assert outcome.trail[1].kind.value == "ERROR"


def test_tc43_ai_timeout_uses_fallback_and_booking_is_saved():
    def slow(h):
        time.sleep(1.2)
        h.send_response(200)
        h.end_headers()
    srv, url = fake_server(slow)
    clinic = Clinic(primary=HttpPredictor(url, TOKEN, timeout_ms=800))
    t = time.perf_counter()
    eid = clinic.book()
    elapsed = time.perf_counter() - t
    srv.shutdown()
    kinds = [r["kind"] for r in clinic.db.query("SELECT kind FROM risk_audit ORDER BY id")]
    assert eid and "TIMEOUT" in kinds and kinds[-1] == "FALLBACK" and elapsed < 1.2


def test_tc44_unapproved_or_broken_model_uses_fallback():
    model = LocalModelPredictor()
    outcome = FallbackPredictor(model, RulePredictor(), {"gb-1.0.0"}).score(vec())
    assert outcome.used_fallback  # gb-1.1.0 not yet approved by a manager
    model.models = [None]  # broken bundle: predict_proba on None raises AttributeError
    outcome = FallbackPredictor(model, RulePredictor(), {"gb-1.1.0"}).score(vec())
    assert outcome.used_fallback and outcome.trail[1].detail == "AttributeError"
    with pytest.raises(PredictorError):
        from noshow_risk.predictors.fallback import validate_result
        validate_result(RulePredictor().predict(vec()), {"gb-1.1.0"})


def test_tc45_e6_case_and_old_model_still_loads(v2):
    e6 = FeatureVector(lead_days=0, same_day=1, age=8, female=0, weekday=2, booking_hour=9,
                       prior_appts=15, prior_noshows=10, prior_noshow_rate=round(10 / 15, 4))
    r = v2.predict(e6)
    assert r.score < 0.20 and r.confidence <= 0.50
    old = LocalModelPredictor(MODEL_FILE_V1)
    assert old.version == "gb-1.0.0" and old.clip == {}
    assert old.predict(e6).score > 0.45  # the weakness is still visible in V1
