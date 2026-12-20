"""Groups G, H, I: non-functional, security, screens, evaluation harness. TC-31 to TC-39."""

import filecmp
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from noshow_risk.domain import Band
from noshow_risk.predictors.http import HttpPredictor
from noshow_risk.predictors.rules import RulePredictor
from noshow_risk.review.service import RiskReviewService
from noshow_risk.predictors.stub import StubPredictor
from openemr_sim.appointments import BookingError, can_open
from risk_service.app import make_server
from tests.conftest import Clinic, form, TODAY, NOW
from tests.test_b_rules import V
from tests.test_c_adapter import TOKEN
from tests.test_e_failures import free_port
from web.labels import risk_panel

ROOT = Path(__file__).resolve().parents[1]


def test_tc31_200_requests_p95(local_model):
    srv = make_server(local_model, TOKEN)
    p = HttpPredictor(f"http://127.0.0.1:{srv.server_address[1]}", TOKEN)
    times = []
    for _ in range(200):
        t = time.perf_counter()
        p.predict(V)
        times.append((time.perf_counter() - t) * 1000)
    srv.shutdown()
    print(f"TC-31: p50 {np.percentile(times, 50):.1f} ms, p95 {np.percentile(times, 95):.1f} ms")
    assert np.percentile(times, 95) <= 800


def test_tc32_concurrent_bookings(local_model):
    clinic = Clinic(primary=local_model)
    results, errors = [], []

    def book(i, slot):
        try:
            results.append(clinic.service.book(form(form_time=slot), TODAY, NOW))
        except BookingError:
            errors.append(i)

    threads = [threading.Thread(target=book, args=(i, f"{8 + i // 6:02d}:{(i % 6) * 10:02d}"))
               for i in range(50)]
    threads += [threading.Thread(target=book, args=(100 + i, "18:00")) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 51 and len(errors) == 19
    rows = clinic.db.query("SELECT source FROM noshow_prediction")
    assert len(rows) == 51 and all(r["source"] == "AI" for r in rows)


def test_tc33_no_secrets_in_files():
    out = subprocess.run([sys.executable, "-m", "scripts.secret_scan"], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


def test_tc34_only_managers_open_manager_pages():
    clinic = Clinic(primary=RulePredictor())
    for user, role in (("reception1", "reception"), ("iqureshi", "doctor")):
        for page in ("S6", "approve_model", "rollback"):
            assert not can_open(clinic.db, user, role, page)
    assert len(clinic.db.query("SELECT * FROM access_log WHERE allowed=0")) == 6
    assert can_open(clinic.db, "manager1", "manager", "S6")


def test_tc35_labels(local_model):
    ai = Clinic(primary=local_model)
    ai.book()
    rule = Clinic(primary=RulePredictor())
    rule.book()
    assert '<span class="label">AI</span>' in risk_panel(ai.listener.last)
    assert "confidence" in risk_panel(ai.listener.last)
    html = risk_panel(rule.listener.last)
    assert '<span class="label">Rule</span>' in html and "confidence" not in html


def test_tc36_service_down_message():
    clinic = Clinic(primary=HttpPredictor(f"http://127.0.0.1:{free_port()}", TOKEN))
    clinic.book()
    assert "AI unavailable: showing a rule-based estimate." in risk_panel(clinic.listener.last)


def test_tc37_review_actions():
    clinic = Clinic(primary=StubPredictor(score=0.41, confidence=0.70))
    for slot in ("11:00", "11:30", "12:00", "12:30"):
        clinic.book(form_time=slot)
    svc = RiskReviewService(clinic.db, clinic.listener)
    ids = [r["id"] for r in svc.pending()]
    svc.accept(ids[0], "manager1")
    svc.change_band(ids[1], "manager1", Band.HIGH)
    svc.reject(ids[2], "manager1")
    svc.regenerate(ids[3], "manager1")
    statuses = [r["status"] for r in clinic.db.query("SELECT status FROM risk_review ORDER BY id")]
    assert statuses[:4] == ["ACCEPTED", "CHANGED", "REJECTED", "REGENERATED"]
    assert clinic.db.query("SELECT COUNT(*) n FROM noshow_prediction WHERE rejected=1")[0]["n"] == 1


def run_eval(out: Path):
    return subprocess.run([sys.executable, "-m", "evaluation.a3_eval", "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True, check=True)


def test_tc38_tc39_evaluation_is_complete_and_reproducible(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    run_eval(a)
    run_eval(b)
    import json
    data = json.loads(a.read_text())
    assert data["rows"] == 46989 and "R2" in data and "AI" in data
    assert filecmp.cmp(a, b, shallow=False)
