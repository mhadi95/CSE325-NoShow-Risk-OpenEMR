"""FeatureBuilder: the nine features from OpenEMR rows, without identifiers."""

from __future__ import annotations

from datetime import date, datetime

from noshow_risk.domain import FeatureError
from noshow_risk.features.schema import FeatureVector


class FeatureBuilder:
    def __init__(self, db) -> None:
        self.db = db

    def build(self, eid: int) -> FeatureVector:
        rows = self.db.query(
            "SELECT e.pc_pid, e.pc_eventDate, e.pc_time, p.DOB, p.sex "
            "FROM openemr_postcalendar_events e JOIN patient_data p ON p.pid = e.pc_pid "
            "WHERE e.pc_eid = ?", (eid,))
        if not rows:
            raise FeatureError("appointment not found")
        row = rows[0]
        try:
            visit = date.fromisoformat(row["pc_eventDate"])
            booked_at = datetime.fromisoformat(row["pc_time"])
            dob = date.fromisoformat(row["DOB"])
        except (TypeError, ValueError) as error:
            raise FeatureError(f"corrupt date field: {error}") from error
        booking_day = booked_at.date()
        lead = (visit - booking_day).days
        if lead < 0:
            raise FeatureError("lead_days: visit before booking")
        age = booking_day.year - dob.year - ((booking_day.month, booking_day.day)
                                             < (dob.month, dob.day))
        # History: visits that took place before the booking day (A3 correction)
        hist = self.db.query(
            "SELECT pc_apptstatus FROM openemr_postcalendar_events "
            "WHERE pc_pid = ? AND pc_eid <> ? AND pc_eventDate < ? "
            "AND pc_apptstatus IN ('@', '>', '<', '?', '~', '!')",
            (row["pc_pid"], eid, booking_day.isoformat()))
        prior = len(hist)
        missed = sum(1 for h in hist if h["pc_apptstatus"] == "?")
        return FeatureVector(
            lead_days=lead, same_day=int(lead == 0), age=age,
            female=int(row["sex"] == "Female"), weekday=visit.weekday(),
            booking_hour=booked_at.hour, prior_appts=min(prior, 400),
            prior_noshows=min(missed, 400),
            prior_noshow_rate=round(missed / prior, 4) if prior else -1.0)
