"""Data access for predictions, snapshots, audit rows, reviews and the model registry."""

from __future__ import annotations

import json

from noshow_risk.domain import RiskResult


class RiskRepository:
    def __init__(self, db) -> None:
        self.db = db

    def save_prediction(self, eid, result: RiskResult, band, needs_review, features) -> int:
        cur = self.db.execute(
            "INSERT INTO noshow_prediction (pc_eid, score, low, high, confidence, band, source, "
            "model_version, latency_ms, needs_review) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (eid, result.score, result.low, result.high, result.confidence, band.value,
             result.source.value, result.model_version, result.latency_ms, int(needs_review)))
        pid = cur.lastrowid
        self.db.execute("INSERT INTO prediction_feature_snapshot (prediction_id, features_json) "
                        "VALUES (?,?)", (pid, json.dumps(features)))
        return pid

    def audit(self, eid, kind, provider, latency_ms=None, detail="") -> None:
        self.db.execute("INSERT INTO risk_audit (pc_eid, kind, provider, latency_ms, detail) "
                        "VALUES (?,?,?,?,?)", (eid, kind, provider, latency_ms, detail))

    def open_review(self, prediction_id, reason) -> int:
        return self.db.execute("INSERT INTO risk_review (prediction_id, status, reason) "
                               "VALUES (?,?,?)", (prediction_id, "PENDING", reason)).lastrowid

    def approved_versions(self) -> set[str]:
        return {r["version"] for r in self.db.query(
            "SELECT version FROM model_registry WHERE approved = 1")}

    def approve(self, version: str, by: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO model_registry (version, approved, approved_by, "
                        "active) VALUES (?,?,?,?)", (version, 1, by, 1))

    def completed_visits(self, facility: int) -> int:
        return self.db.query(
            "SELECT COUNT(*) AS n FROM openemr_postcalendar_events WHERE pc_facility = ? "
            "AND pc_apptstatus IN ('>', '?')", (facility,))[0]["n"]
