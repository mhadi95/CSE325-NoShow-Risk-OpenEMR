"""RiskReviewService: accept, change band, reject or regenerate an estimate (FR-04)."""

from __future__ import annotations

from datetime import datetime

from noshow_risk.domain import Band


class RiskReviewService:
    def __init__(self, db, listener=None) -> None:
        self.db, self.listener = db, listener

    def pending(self) -> list:
        return self.db.query("SELECT * FROM risk_review WHERE status='PENDING' ORDER BY id")

    def _close(self, review_id, status, reviewer, band, comment) -> None:
        self.db.execute("UPDATE risk_review SET status=?, reviewer=?, final_band=?, comment=?, "
                        "decided_at=? WHERE id=?",
                        (status, reviewer, band, comment, datetime.now().isoformat(), review_id))

    def accept(self, review_id, reviewer, comment="") -> None:
        band = self.db.query("SELECT p.band FROM risk_review r JOIN noshow_prediction p "
                             "ON p.id=r.prediction_id WHERE r.id=?", (review_id,))[0]["band"]
        self._close(review_id, "ACCEPTED", reviewer, band, comment)

    def change_band(self, review_id, reviewer, band: Band, comment="") -> None:
        self._close(review_id, "CHANGED", reviewer, band.value, comment)

    def reject(self, review_id, reviewer, comment="") -> None:
        self._close(review_id, "REJECTED", reviewer, None, comment)
        self.db.execute("UPDATE noshow_prediction SET rejected=1 WHERE id=(SELECT prediction_id "
                        "FROM risk_review WHERE id=?)", (review_id,))

    def regenerate(self, review_id, reviewer) -> None:
        eid = self.db.query("SELECT p.pc_eid FROM risk_review r JOIN noshow_prediction p "
                            "ON p.id=r.prediction_id WHERE r.id=?", (review_id,))[0]["pc_eid"]
        self._close(review_id, "REGENERATED", reviewer, None, "")
        self.listener._assess(eid)
