"""Group C: AI component and adapter (REQ-05 to REQ-08). TC-09 to TC-14."""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from noshow_risk.domain import PredictorError, PredictorTimeoutError, RiskResult
from noshow_risk.module import make_primary
from noshow_risk.predictors.http import HttpPredictor
from risk_service.app import make_server
from tests.conftest import Clinic
from tests.test_b_rules import V

TOKEN = "test-token-not-a-secret"


@pytest.fixture(scope="module")
def service(local_model_module):
    srv = make_server(local_model_module, TOKEN)
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def local_model_module():
    return make_primary("local")


def fake_server(handler_body):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            handler_body(self)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_tc09_http_adapter_returns_standard_result(service, local_model_module):
    res = HttpPredictor(service, TOKEN).predict(V)
    assert isinstance(res, RiskResult)
    assert res.confidence is not None and res.model_version == local_model_module.version and res.latency_ms > 0


def test_tc10_swap_provider_by_configuration(service, local_model_module):
    scores = {}
    for provider, kw in [("stub", {}), ("http", {"url": service, "token": TOKEN}),
                         ("local", {}), ("rules", {})]:
        p = make_primary(provider, **kw)
        clinic = Clinic(primary=p)
        clinic.book()
        scores[provider] = clinic.db.query("SELECT score, model_version FROM noshow_prediction")[0]
    assert scores["http"]["score"] == pytest.approx(scores["local"]["score"])
    assert scores["stub"]["model_version"] == "stub-1.0.0"


BAD_BODIES = [b"not json", b"{}", b'{"score": "high"}', b"[]", b'{"score": null}',
              b'{"score": 0.4, "low": 0.3}', b'{"score": 0.4, "low": 0.3, "high": 0.5}', b""]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_tc11_bad_bodies_raise_predictor_error(body):
    def send(h):
        h.send_response(200)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)
    srv, url = fake_server(send)
    with pytest.raises(PredictorError):
        HttpPredictor(url, TOKEN).predict(V)
    srv.shutdown()


@pytest.mark.parametrize("status", [302, 404, 422, 500, 503])
def test_tc11_bad_status_raises_predictor_error(status):
    def send(h):
        h.send_response(status)
        h.send_header("Content-Length", "2")
        h.end_headers()
        h.wfile.write(b"{}")
    srv, url = fake_server(send)
    with pytest.raises(PredictorError):
        HttpPredictor(url, TOKEN).predict(V)
    srv.shutdown()


def test_tc12_confident_medium_is_accepted():
    from noshow_risk.predictors.stub import StubPredictor
    clinic = Clinic(primary=StubPredictor(score=0.41, confidence=0.85))
    clinic.book()
    assert not clinic.db.query("SELECT * FROM risk_review")


def test_tc13_uncertain_medium_goes_to_review():
    from noshow_risk.predictors.stub import StubPredictor
    clinic = Clinic(primary=StubPredictor(score=0.41, confidence=0.75))
    clinic.book()
    assert clinic.db.query("SELECT status FROM risk_review")[0]["status"] == "PENDING"


def test_tc14_timeout_triggers_the_fallback():
    def slow(h):
        time.sleep(2)
        h.send_response(200)
        h.end_headers()
    srv, url = fake_server(slow)
    clinic = Clinic(primary=HttpPredictor(url, TOKEN, timeout_ms=200))
    t = time.perf_counter()
    clinic.book()
    assert time.perf_counter() - t < 1.0
    kinds = [r["kind"] for r in clinic.db.query("SELECT kind FROM risk_audit ORDER BY id")]
    assert "TIMEOUT" in kinds and kinds[-1] == "FALLBACK"
    srv.shutdown()


def test_tc14_slow_drip_is_stopped():
    def drip(h):
        h.send_response(200)
        h.send_header("Content-Length", "1000")
        h.end_headers()
        try:
            for _ in range(100):
                h.wfile.write(b" ")
                h.wfile.flush()
                time.sleep(0.05)
        except (ConnectionError, socket.error):
            pass
    srv, url = fake_server(drip)
    t = time.perf_counter()
    with pytest.raises(PredictorTimeoutError):
        HttpPredictor(url, TOKEN, timeout_ms=200).predict(V)
    assert time.perf_counter() - t < 0.4
    srv.shutdown()


def test_service_rejects_unknown_field(service):
    import http.client
    from urllib.parse import urlparse
    u = urlparse(service)
    conn = http.client.HTTPConnection(u.hostname, u.port)
    body = dict(V.as_dict(), phone="0300-0000001")
    conn.request("POST", "/score", json.dumps(body), {"Authorization": f"Bearer {TOKEN}"})
    assert conn.getresponse().status == 422
