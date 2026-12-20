"""Risk Scoring Service: POST /score with a bearer token. Answers 422 to any unknown field."""

from __future__ import annotations

import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from noshow_risk.domain import FeatureError
from noshow_risk.features.schema import FeatureVector


def make_server(predictor, token: str, host: str = "127.0.0.1", port: int = 0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean; requests are audited by caller
            pass

        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802
            if self.path != "/score":
                return self._send(404, {"error": "not found"})
            auth = self.headers.get("Authorization", "")
            if not hmac.compare_digest(auth, f"Bearer {token}"):
                return self._send(401, {"error": "unauthorised"})
            length = int(self.headers.get("Content-Length", 0))
            try:
                vector = FeatureVector.from_mapping(json.loads(self.rfile.read(length)))
            except (FeatureError, ValueError) as error:
                return self._send(422, {"error": str(error)})
            r = predictor.predict(vector)
            return self._send(200, {"score": r.score, "low": r.low, "high": r.high,
                                    "confidence": r.confidence, "model_version": r.model_version,
                                    "factors": list(r.factors)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    from noshow_risk.predictors.local import LocalModelPredictor

    srv = make_server(LocalModelPredictor(), os.environ["RISK_SERVICE_TOKEN"], port=8001)
    print(f"Risk Scoring Service on http://127.0.0.1:{srv.server_address[1]}")
    threading.Event().wait()
