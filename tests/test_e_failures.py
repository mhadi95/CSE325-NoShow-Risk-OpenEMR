"""Group E: failure injection (REQ-13, REQ-01, REQ-03, REQ-14). TC-20 to TC-25."""

import socket
import time

import pytest

from noshow_risk.domain import FeatureError
from noshow_risk.features.schema import FeatureVector
from noshow_risk.predictors.http import HttpPredictor
from noshow_risk.predictors.stub import StubPredictor
from risk_service.app import make_server
from tests.conftest import Clinic
from tests.test_c_adapter import TOKEN, fake_server


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_tc20_service_down_uses_fallback():
    clinic = Clinic(primary=HttpPredictor(f"http://127.0.0.1:{free_port()}", TOKEN))
    clinic.book()
    audit = clinic.db.query("SELECT kind, detail, provider FROM risk_audit ORDER BY id")
    # On Windows a closed port is retried until the time limit, so TIMEOUT is also correct
    assert any(a["kind"] in ("ERROR", "TIMEOUT") and a["provider"] == "http" for a in audit)
    assert clinic.listener.last["record"]["source"] == "RULE_FALLBACK"
    assert clinic.book(form_time="12:00")


def test_tc21_slow_answer():
    def slow(h):
        time.sleep(1.5)
        h.send_response(200)
        h.end_headers()
    srv, url = fake_server(slow)
    clinic = Clinic(primary=HttpPredictor(url, TOKEN, timeout_ms=800))
    t = time.perf_counter()
    clinic.book()
    assert 0.8 <= time.perf_counter() - t < 1.3
    assert "TIMEOUT" in [r["kind"] for r in clinic.db.query("SELECT kind FROM risk_audit")]
    srv.shutdown()


@pytest.mark.parametrize("change", [
    "UPDATE patient_data SET DOB='not-a-date' WHERE pid=1",
    "UPDATE patient_data SET DOB='1850-01-01' WHERE pid=1",
    "UPDATE openemr_postcalendar_events SET pc_time='2027-02-01T09:00:00' WHERE pc_eid=(SELECT MAX(pc_eid) FROM openemr_postcalendar_events)",  # noqa: E501
])
def test_tc22_corrupt_data_is_refused(change, clinic):
    from datetime import date
    from openemr_sim.appointments import parse_booking  # noqa: F401
    eid = clinic.book()
    clinic.db.execute("DELETE FROM noshow_prediction")
    clinic.db.execute(change)
    calls = clinic.primary  # local model; count via audit rows
    before = clinic.db.query("SELECT COUNT(*) n FROM risk_audit WHERE kind='REQUEST'")[0]["n"]
    clinic.listener._assess(eid)
    after = clinic.db.query("SELECT COUNT(*) n FROM risk_audit WHERE kind='REQUEST'")[0]["n"]
    assert after == before and calls
    err = clinic.db.query("SELECT detail FROM risk_audit WHERE kind='ERROR' ORDER BY id DESC")[0]
    assert any(f in err["detail"] for f in ("date", "age", "lead_days"))
    assert not clinic.db.query("SELECT * FROM noshow_prediction")
    assert date  # imported for clarity


def test_tc23_reversed_range_is_blocked():
    clinic = Clinic(primary=StubPredictor(score=0.41, low=0.9, high=0.1, confidence=0.9))
    clinic.book()
    rec = clinic.listener.last["record"]
    assert rec["source"] == "RULE_FALLBACK"
    if rec["band"] in ("MEDIUM", "HIGH"):
        assert clinic.db.query("SELECT status FROM risk_review")[0]["status"] == "PENDING"


def test_tc24_sensitive_data_is_blocked(local_model):
    base = FeatureVector(lead_days=20, same_day=0, age=43, female=0, weekday=0, booking_hour=21,
                         prior_appts=5, prior_noshows=2, prior_noshow_rate=0.4).as_dict()
    with pytest.raises(FeatureError):
        FeatureVector.from_mapping(dict(base, phone="0300-0000001"))
    with pytest.raises(FeatureError):
        FeatureVector.from_mapping(dict(base, comments="HIV positive"))
    srv = make_server(local_model, TOKEN)
    import http.client
    import json
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
    conn.request("POST", "/score", json.dumps(dict(base, comments="HIV positive")),
                 {"Authorization": f"Bearer {TOKEN}"})
    assert conn.getresponse().status == 422
    srv.shutdown()
    with pytest.raises(ValueError):
        HttpPredictor("http://example.org:8001", TOKEN)


def test_tc25_wrong_token(local_model, caplog):
    srv = make_server(local_model, TOKEN)
    clinic = Clinic(primary=HttpPredictor(f"http://127.0.0.1:{srv.server_address[1]}", "wrong-key"))
    clinic.book()
    audit = clinic.db.query("SELECT kind, detail FROM risk_audit ORDER BY id")
    assert any("HTTP 401" in a["detail"] for a in audit) and audit[-1]["kind"] == "FALLBACK"
    assert "wrong-key" not in str([tuple(a) for a in audit]) + caplog.text
    srv.shutdown()
