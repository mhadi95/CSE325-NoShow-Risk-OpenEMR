"""AppointmentRiskListener: score a booking after it is saved (FR-01)."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid

from noshow_risk.domain import FeatureError, Settings
from noshow_risk.features.builder import FeatureBuilder
from noshow_risk.policy.guard import decide

log = logging.getLogger("noshow_risk")


class AppointmentRiskListener:
    def __init__(self, db, scorer, repository, settings: Settings | None = None,
                 enabled: bool = True) -> None:
        self.db, self.scorer, self.repo = db, scorer, repository
        self.settings = settings or Settings()
        self.builder = FeatureBuilder(db)
        self.enabled = enabled
        self.last: dict | None = None

    def __call__(self, payload: dict) -> None:
        self._assess(payload["eid"])

    def _assess(self, eid: int) -> None:
        self.last = None
        if not self.enabled:
            return
        facility = self.db.query("SELECT pc_facility FROM openemr_postcalendar_events "
                                 "WHERE pc_eid=?", (eid,))[0]["pc_facility"]
        done = self.repo.completed_visits(facility)
        if done < self.settings.min_completed_visits:
            self.last = {"state": "EMPTY", "completed": done}
            return
        try:
            vector = self.builder.build(eid)
        except FeatureError as error:
            self.repo.audit(eid, "ERROR", "features", detail=str(error))
            self.last = {"state": "NO_ESTIMATE", "error": str(error)}
            return
        outcome = self.scorer.score(vector)
        for event in outcome.trail:
            self.repo.audit(eid, event.kind.value, event.provider, event.latency_ms, event.detail)
        if outcome.result is None:
            self.last = {"state": "NO_ESTIMATE", "error": "both methods failed"}
            return
        result = outcome.result
        decision = decide(result, bool(vector.same_day), self.settings)
        pid = self.repo.save_prediction(eid, result, decision.band, decision.needs_review,
                                        vector.as_dict())
        if decision.needs_review:
            self.repo.open_review(pid, decision.reason)
        record = {"event": "risk_scored", "request_id": uuid.uuid4().hex,
                  "request_hash": hashlib.sha256(json.dumps(vector.as_dict(), sort_keys=True)
                                                 .encode()).hexdigest(),
                  "prediction_id": pid, "source": result.source.value,
                  "score": round(result.score, 4), "confidence": result.confidence,
                  "band": decision.band.value, "needs_review": decision.needs_review,
                  "latency_ms": round(result.latency_ms, 1), "model_version": result.model_version}
        log.info(json.dumps(record))
        self.last = {"state": "SCORED", "record": record, "decision": decision,
                     "result": result, "outcome": outcome}
