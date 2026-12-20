"""Group D: integration and data (REQ-09 to REQ-12, REQ-04). TC-15 to TC-19."""

import json
import logging

from noshow_risk.domain import Band
from noshow_risk.review.service import RiskReviewService
from noshow_risk.predictors.stub import StubPredictor
from tests.conftest import Clinic
from web.labels import risk_panel


def test_tc15_complete_operation(clinic):
    eid = clinic.book()
    state = clinic.listener.last
    assert state["state"] == "SCORED" and state["record"]["source"] == "AI"
    html = risk_panel(state)
    assert '<span class="label">AI</span>' in html and clinic.primary.version in html
    feats = json.loads(clinic.db.query("SELECT features_json FROM prediction_feature_snapshot")[0][0])
    assert feats["lead_days"] == 20 and feats["prior_appts"] == 5 and feats["prior_noshows"] == 2
    assert eid


def test_tc16_prediction_stored_with_metadata(clinic):
    eid = clinic.book()
    row = clinic.db.query("SELECT * FROM noshow_prediction")[0]
    assert row["pc_eid"] == eid and row["model_version"] == clinic.primary.version
    assert row["confidence"] is not None and row["created_at"] and row["latency_ms"] > 0
    assert clinic.db.query("SELECT COUNT(*) n FROM prediction_feature_snapshot")[0]["n"] == 1


def test_tc17_log_is_complete_and_safe(clinic, caplog):
    with caplog.at_level(logging.INFO, logger="noshow_risk"):
        clinic.book()
    record = json.loads(caplog.records[-1].getMessage())
    for key in ("request_id", "request_hash", "score", "confidence", "band", "latency_ms",
                "model_version"):
        assert key in record
    text = caplog.text + json.dumps([tuple(r) for r in clinic.db.query("SELECT * FROM risk_audit")])
    for secret in ("Kamran", "Javed", "0300-0000001", "1983-05-02", "test-token"):
        assert secret not in text


def test_tc18_review_decisions_are_stored():
    clinic = Clinic(primary=StubPredictor(score=0.41, confidence=0.70))
    clinic.book()
    clinic.book(form_time="12:00")
    svc = RiskReviewService(clinic.db, clinic.listener)
    first, second = [r["id"] for r in svc.pending()]
    svc.accept(first, "manager1")
    svc.change_band(second, "reception1", Band.LOW, "Patient confirmed by phone")
    rows = clinic.db.query("SELECT status, reviewer, final_band, comment, decided_at FROM risk_review")
    assert rows[0]["status"] == "ACCEPTED" and rows[1]["final_band"] == "LOW"
    assert rows[1]["comment"] == "Patient confirmed by phone" and rows[1]["decided_at"]


def test_tc19_scoring_does_not_change_openemr_tables(local_model):
    tables = ["patient_data", "openemr_postcalendar_events", "patient_tracker", "facility", "users"]
    on = Clinic(primary=local_model)
    off = Clinic(primary=local_model, enabled=False)
    on.book()
    off.book()
    a, b = on.db.snapshot(tables), off.db.snapshot(tables)
    strip = lambda rows: [r for r in rows]  # noqa: E731
    assert {t: strip(a[t]) for t in tables} == {t: strip(b[t]) for t in tables}
