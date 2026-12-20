"""HTTP provider: calls the Risk Scoring Service with a total time limit.

Uses http.client directly, so proxy settings are ignored and data cannot leave the clinic
by accident. The address must be on the allow-list.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
from urllib.parse import urlparse

from noshow_risk.domain import PredictorError, PredictorTimeoutError, RiskResult, Source
from noshow_risk.features.schema import FeatureVector

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


class HttpPredictor:
    name = "http"

    def __init__(self, url: str, token: str, timeout_ms: int = 800) -> None:
        parsed = urlparse(url)
        if parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError(f"service address {parsed.hostname!r} is not on the allow-list")
        self.host, self.port = parsed.hostname, parsed.port or 80
        self.token, self.timeout_s = token, timeout_ms / 1000

    def predict(self, vector: FeatureVector) -> RiskResult:
        start = time.perf_counter()
        deadline = start + self.timeout_s
        body = json.dumps(vector.as_dict())
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            conn.request("POST", "/score", body=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
            response = conn.getresponse()
            chunks = []
            while True:
                if time.perf_counter() > deadline:
                    raise PredictorTimeoutError("total time limit reached while reading")
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.01, deadline - time.perf_counter()))
                chunk = response.read1(4096) if hasattr(response, "read1") else response.read(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        except (socket.timeout, TimeoutError) as error:
            raise PredictorTimeoutError(f"timeout after {self.timeout_s:.2f}s") from error
        except PredictorError:
            raise
        except (OSError, http.client.HTTPException) as error:
            raise PredictorError(f"{type(error).__name__}") from error
        finally:
            conn.close()
        if response.status != 200:
            raise PredictorError(f"HTTP {response.status}")
        try:
            data = json.loads(b"".join(chunks))
            return RiskResult(score=float(data["score"]), low=float(data["low"]),
                              high=float(data["high"]),
                              confidence=None if data["confidence"] is None
                              else float(data["confidence"]),
                              model_version=str(data["model_version"]), source=Source.AI,
                              latency_ms=(time.perf_counter() - start) * 1000,
                              factors=tuple(data.get("factors", ())))
        except (ValueError, KeyError, TypeError) as error:
            raise PredictorError(f"bad body: {type(error).__name__}") from error
