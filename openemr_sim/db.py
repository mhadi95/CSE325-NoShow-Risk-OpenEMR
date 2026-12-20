"""SQLite tables with the OpenEMR names used by the booking workflow, plus the AI tables."""

from __future__ import annotations

import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS patient_data (
    pid INTEGER PRIMARY KEY, fname TEXT, lname TEXT, DOB TEXT, sex TEXT, phone_cell TEXT);
CREATE TABLE IF NOT EXISTS facility (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT, role TEXT);
CREATE TABLE IF NOT EXISTS openemr_postcalendar_events (
    pc_eid INTEGER PRIMARY KEY AUTOINCREMENT, pc_catid INTEGER, pc_pid INTEGER,
    pc_aid INTEGER, pc_facility INTEGER, pc_title TEXT, pc_hometext TEXT,
    pc_eventDate TEXT, pc_startTime TEXT, pc_endTime TEXT, pc_duration INTEGER,
    pc_apptstatus TEXT DEFAULT '-', pc_time TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_slot ON openemr_postcalendar_events
    (pc_aid, pc_eventDate, pc_startTime);
CREATE TABLE IF NOT EXISTS patient_tracker (
    id INTEGER PRIMARY KEY AUTOINCREMENT, eid INTEGER, pid INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS globals (gl_name TEXT PRIMARY KEY, gl_value TEXT);
-- AI tables (A2 Section 3)
CREATE TABLE IF NOT EXISTS noshow_prediction (
    id INTEGER PRIMARY KEY AUTOINCREMENT, pc_eid INTEGER, score REAL, low REAL, high REAL,
    confidence REAL, band TEXT, source TEXT, model_version TEXT, latency_ms REAL,
    needs_review INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP, rejected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS prediction_feature_snapshot (
    id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER, features_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS risk_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, pc_eid INTEGER, kind TEXT, provider TEXT,
    latency_ms REAL, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS risk_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER, status TEXT, reason TEXT,
    reviewer TEXT, final_band TEXT, comment TEXT, decided_at TEXT);
CREATE TABLE IF NOT EXISTS model_registry (
    version TEXT PRIMARY KEY, approved INTEGER, approved_by TEXT, active INTEGER);
CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, page TEXT, allowed INTEGER);
"""


class Database:
    """One connection guarded by a lock (enough for the simulation and concurrency tests)."""

    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, params)

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    def snapshot(self, tables: list[str]) -> dict[str, list[tuple]]:
        return {t: [tuple(r) for r in self.query(f"SELECT * FROM {t} ORDER BY 1")]  # noqa: S608
                for t in tables}
