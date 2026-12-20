"""Shared fixtures: a clinic database with fictional patients and the wired module."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from noshow_risk.data.repository import RiskRepository
from noshow_risk.domain import Settings
from noshow_risk.listener import AppointmentRiskListener
from noshow_risk.module import make_primary, make_scorer, register
from noshow_risk.predictors.local import LocalModelPredictor
from openemr_sim.appointments import AppointmentService, EventDispatcher
from openemr_sim.db import Database

TODAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 21, 0)


def seed(db: Database, completed_main: int = 3000, completed_small: int = 32) -> None:
    db.execute("INSERT INTO facility VALUES (1,'Main Clinic'),(2,'Small Clinic')")
    db.execute("INSERT INTO users VALUES (7,'iqureshi','doctor'),(8,'reception1','reception'),"
               "(9,'manager1','manager')")
    patients = [(1, "Kamran", "Javed", "1983-05-02", "Male", "0300-0000001"),
                (2, "Ayesha", "Khan", "1990-01-10", "Female", "0300-0000002"),
                (3, "Bilal", "Ahmed", "1950-07-21", "Male", "0300-0000003"),
                (4, "Sana", "Malik", "2015-03-30", "Female", "0300-0000004")]
    db.conn.executemany("INSERT INTO patient_data VALUES (?,?,?,?,?,?)", patients)
    rows = []
    start = date(2025, 1, 1)
    for i in range(completed_main):
        rows.append((1, 99, None, 1, "History", "", (start + timedelta(days=i % 600)).isoformat(),
                     "09:00", "09:15", 900, ">" if i % 5 else "?", "2024-12-01T09:00:00"))
    for i in range(completed_small):
        rows.append((1, 99, None, 2, "History", "", (start + timedelta(days=i)).isoformat(),
                     "09:00", "09:15", 900, ">", "2024-12-01T09:00:00"))
    # Kamran: 5 earlier visits, 2 missed
    for i, status in enumerate([">", "?", ">", "?", ">"]):
        rows.append((1, 1, None, 1, "Office Visit", "", f"2026-0{i + 3}-10", "10:00", "10:15",
                     900, status, "2026-01-01T10:00:00"))
    db.conn.executemany(
        "INSERT INTO openemr_postcalendar_events (pc_catid, pc_pid, pc_aid, pc_facility, pc_title,"
        " pc_hometext, pc_eventDate, pc_startTime, pc_endTime, pc_duration, pc_apptstatus, pc_time)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def form(**overrides) -> dict:
    base = {"form_category": "5", "form_title": "Office Visit", "form_pid": "1",
            "form_provider": "7", "form_facility": "1", "form_date": "2027-01-04",
            "form_time": "11:00", "form_duration": "15", "form_comments": ""}
    base.update({k: str(v) for k, v in overrides.items()})
    return base


class Clinic:
    def __init__(self, primary=None, settings=None, enabled=True, approve=True):
        self.db = Database()
        seed(self.db)
        self.repo = RiskRepository(self.db)
        self.primary = primary if primary is not None else make_primary("local")
        if approve:
            for v in ("gb-1.0.0", "gb-1.1.0", "stub-1.0.0", "rules-1.0.0"):
                self.repo.approve(v, "manager1")
        self.scorer = make_scorer(self.primary, self.repo.approved_versions)
        self.listener = AppointmentRiskListener(self.db, self.scorer, self.repo,
                                                settings or Settings(), enabled)
        self.dispatcher = EventDispatcher()
        register(self.dispatcher, self.listener)
        self.service = AppointmentService(self.db, self.dispatcher)

    def book(self, **overrides) -> int:
        return self.service.book(form(**overrides), TODAY, NOW)


@pytest.fixture(scope="session")
def local_model():
    return LocalModelPredictor()


@pytest.fixture
def clinic(local_model):
    return Clinic(primary=local_model)
