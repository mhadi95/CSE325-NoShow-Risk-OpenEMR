"""Group F: AI-specific behaviour (REQ-15, REQ-07, REQ-16). TC-26 to TC-30."""

import numpy as np
import pytest

from noshow_risk.domain import Settings, band_for
from noshow_risk.features.dataset import load_features, split
from noshow_risk.features.schema import FEATURE_ORDER, FeatureVector
from noshow_risk.predictors.stub import StubPredictor
from tests.conftest import Clinic
from tests.test_b_rules import V
from web.labels import risk_panel


def test_tc26_stable_output(local_model):
    assert len({local_model.predict(V).score for _ in range(10)}) == 1


def to_vector(rec) -> FeatureVector:
    return FeatureVector(**{k: (float(rec[k]) if k == "prior_noshow_rate" else int(rec[k]))
                            for k in FEATURE_ORDER})


def test_tc27_small_changes_rarely_change_the_band(local_model):
    _, _, test = split(load_features())
    rows = test.sample(150, random_state=42).to_dict("records")
    s = Settings()
    changes, total, deltas = 0, 0, []
    for rec in rows:
        base = local_model.predict(to_vector(rec)).score
        for key, step, top in (("booking_hour", 1, 23), ("age", 1, 115), ("lead_days", 1, 365)):
            if rec[key] + step > top or (key == "lead_days" and rec[key] == 0):
                continue
            other = dict(rec)
            other[key] = rec[key] + step
            new = local_model.predict(to_vector(other)).score
            total += 1
            deltas.append(abs(new - base))
            changes += band_for(new, s) != band_for(base, s)
    print(f"TC-27: {total} pairs, {changes / total:.1%} band changes, median "
          f"{np.median(deltas):.3f}, largest {max(deltas):.3f}")
    assert changes / total <= 0.10


@pytest.mark.parametrize("name,change", [
    ("longest lead", dict(lead_days=365)), ("oldest patient", dict(age=115)),
    ("many visits", dict(prior_appts=400, prior_noshows=0, prior_noshow_rate=0.0)),
    ("3 am booking", dict(booking_hour=3))])
def test_tc28_unusual_input_is_not_trusted(local_model, name, change):
    vec = FeatureVector(**dict(V.as_dict(), **change))
    assert local_model.predict(vec).confidence <= 0.50, name


def test_tc29_confidence_exactly_080_is_accepted():
    for _ in range(5):
        clinic = Clinic(primary=StubPredictor(score=0.41, confidence=0.80))
        clinic.book()
        assert not clinic.db.query("SELECT * FROM risk_review")


def test_tc30_small_facility_gets_empty_state(clinic):
    clinic.book(form_facility=2)
    state = clinic.listener.last
    assert state == {"state": "EMPTY", "completed": 32}
    assert "32 of 3,000" in risk_panel(state)
    assert not clinic.db.query("SELECT * FROM noshow_prediction")
