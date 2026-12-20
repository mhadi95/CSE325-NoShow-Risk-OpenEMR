"""Booking workflow: parse_booking (Add/Edit Event checks), InsertEvent, AppointmentSetEvent.

This package imports nothing from the AI module (NFR-03, REQ-04).
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from openemr_sim.db import Database

LEAD_MAX_DAYS = 365
TITLE_MAX = 150
COMMENT_MAX = 1000
DURATION_MIN, DURATION_MAX = 5, 480
_TAG = re.compile(r"<\s*/?\s*(script|iframe|object|embed|img|svg)\b", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class BookingRequest:
    category: int
    title: str
    patient: int
    provider: int
    facility: int
    day: date
    start: time
    duration_min: int
    comments: str

    @property
    def end(self) -> time:
        return (datetime.combine(self.day, self.start) + timedelta(minutes=self.duration_min)).time()


class BookingError(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(errors.values()))
        self.errors = errors


def _whole_number(form, key, label, errors):
    raw = str(form.get(key, "")).strip()
    if not raw:
        errors[key] = f"{label} is required."
        return None
    if not re.fullmatch(r"-?\d+", raw):
        errors[key] = f"{label} must be a whole number."
        return None
    return int(raw)


def _clean_text(raw: str) -> str:
    return _CONTROL.sub("", raw).strip()


def _required_text(form, key, label, limit, errors):
    raw = _clean_text(str(form.get(key, "")))
    if not raw:
        errors[key] = f"{label} is required."
    elif len(raw) > limit:
        errors[key] = f"{label} must be at most {limit} characters."
    elif _TAG.search(raw):
        errors[key] = f"{label} must not contain HTML tags."
    return raw


def _optional_text(form, key, label, limit, errors):
    raw = _clean_text(str(form.get(key, "")))
    if len(raw) > limit:
        errors[key] = f"{label} must be at most {limit} characters."
    elif _TAG.search(raw):
        errors[key] = f"{label} must not contain HTML tags."
    return raw


def _visit_day(form, today, errors):
    raw = str(form.get("form_date", "")).strip()
    if not raw:
        errors["form_date"] = "Date is required."
        return None
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        errors["form_date"] = "Date must be a valid date (YYYY-MM-DD)."
        return None
    if not 0 <= (day - today).days <= LEAD_MAX_DAYS:
        errors["form_date"] = f"Date must be today or up to {LEAD_MAX_DAYS} days ahead."
    return day


def _start_time(form, errors):
    raw = str(form.get("form_time", "")).strip()
    if not raw:
        errors["form_time"] = "Time is required."
        return None
    try:
        return time.fromisoformat(raw)
    except ValueError:
        errors["form_time"] = "Time must be HH:MM."
        return None


def _duration(form, errors):
    value = _whole_number(form, "form_duration", "Duration", errors)
    if value is not None and not DURATION_MIN <= value <= DURATION_MAX:
        errors["form_duration"] = f"Duration must be {DURATION_MIN} to {DURATION_MAX} minutes."
    return value


def parse_booking(form: dict, today: date) -> BookingRequest:
    errors: dict[str, str] = {}
    request = dict(
        category=_whole_number(form, "form_category", "Category", errors),
        title=_required_text(form, "form_title", "Title", TITLE_MAX, errors),
        patient=_whole_number(form, "form_pid", "Patient", errors),
        provider=_whole_number(form, "form_provider", "Provider", errors),
        facility=_whole_number(form, "form_facility", "Facility", errors),
        day=_visit_day(form, today, errors),
        start=_start_time(form, errors),
        duration_min=_duration(form, errors),
        comments=_optional_text(form, "form_comments", "Comments", COMMENT_MAX, errors),
    )
    if not errors:
        begin = datetime.combine(request["day"], request["start"])
        if (begin + timedelta(minutes=request["duration_min"])).date() != request["day"]:
            errors["form_duration"] = "The appointment must end on the same day."  # D-02
    if errors:
        raise BookingError(errors)
    return BookingRequest(**request)


class EventDispatcher:
    def __init__(self) -> None:
        self.listeners: dict[str, list] = {}

    def add_listener(self, name: str, callback) -> None:
        self.listeners.setdefault(name, []).append(callback)

    def dispatch(self, name: str, payload: dict) -> None:
        for callback in self.listeners.get(name, []):
            try:
                callback(payload)
            except Exception:  # noqa: BLE001  a listener must never break the booking
                pass


class AppointmentService:
    def __init__(self, db: Database, dispatcher: EventDispatcher | None = None) -> None:
        self.db = db
        self.dispatcher = dispatcher or EventDispatcher()

    def book(self, form: dict, today: date, now: datetime | None = None) -> int:
        req = parse_booking(form, today)
        for table, key in (("patient_data", req.patient), ("users", req.provider),
                           ("facility", req.facility)):
            if not self.db.query(f"SELECT 1 FROM {table} WHERE {'pid' if table == 'patient_data' else 'id'}=?",  # noqa: S608,E501
                                 (key,)):
                raise BookingError({table: f"Unknown {table} reference."})
        now = now or datetime.now()
        try:
            with self.db.lock:
                cur = self.db.execute(
                    "INSERT INTO openemr_postcalendar_events (pc_catid, pc_pid, pc_aid, "
                    "pc_facility, pc_title, pc_hometext, pc_eventDate, pc_startTime, pc_endTime, "
                    "pc_duration, pc_apptstatus, pc_time) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (req.category, req.patient, req.provider, req.facility, req.title,
                     req.comments, req.day.isoformat(), req.start.strftime("%H:%M"),
                     req.end.strftime("%H:%M"), req.duration_min * 60, "-",
                     now.isoformat(timespec="seconds")))
                eid = cur.lastrowid
                self.db.execute("INSERT INTO patient_tracker (eid, pid, status) VALUES (?,?,?)",
                                (eid, req.patient, "-"))
        except sqlite3.IntegrityError as error:
            raise BookingError({"form_time": "This slot is already booked."}) from error
        self.dispatcher.dispatch("AppointmentSetEvent", {"eid": eid, "today": today, "now": now})
        return eid


ROLE_PAGES = {"manager": {"S1", "S2", "S3", "S4", "S5", "S6"},
              "reception": {"S1", "S2", "S3", "S4", "S5"},
              "doctor": {"S1", "S5"}}
MANAGER_PAGES = {"S6", "approve_model", "rollback"}


def can_open(db: Database, username: str, role: str, page: str) -> bool:
    """acl check; every refusal is logged."""
    allowed = page in ROLE_PAGES.get(role, set()) or (role == "manager" and page in MANAGER_PAGES)
    db.execute("INSERT INTO access_log (username, page, allowed) VALUES (?,?,?)",
               (username, page, int(allowed)))
    return allowed
