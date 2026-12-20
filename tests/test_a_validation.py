"""Group A: input validation (REQ-01, REQ-02). TC-01 to TC-05."""

import pytest

from openemr_sim.appointments import BookingError, parse_booking
from tests.conftest import TODAY, form

REQUIRED = ["form_category", "form_title", "form_pid", "form_provider", "form_facility",
            "form_date", "form_time", "form_duration"]


def test_tc01_complete_valid_form():
    req = parse_booking(form(), TODAY)
    assert req.end.strftime("%H:%M") == "11:15"


@pytest.mark.parametrize("field", REQUIRED)
def test_tc02_required_field_missing(field, clinic):
    calls_before = clinic.db.query("SELECT COUNT(*) n FROM risk_audit")[0]["n"]
    with pytest.raises(BookingError) as err:
        clinic.service.book(form(**{field: ""}), TODAY)
    assert "required" in err.value.errors[field]
    assert clinic.db.query("SELECT COUNT(*) n FROM risk_audit")[0]["n"] == calls_before


def test_tc03_type_errors():
    with pytest.raises(BookingError) as err:
        parse_booking(form(form_duration="fifteen", form_pid="10.5"), TODAY)
    assert err.value.errors["form_duration"] == "Duration must be a whole number."
    assert err.value.errors["form_pid"] == "Patient must be a whole number."


@pytest.mark.parametrize("duration,ok", [(4, False), (5, True), (480, True), (481, False),
                                         (-5, False)])
def test_tc04_duration_boundaries(duration, ok):
    f = form(form_duration=duration, form_time="08:00")
    if ok:
        parse_booking(f, TODAY)
    else:
        with pytest.raises(BookingError):
            parse_booking(f, TODAY)


@pytest.mark.parametrize("days,ok", [(-1, False), (0, True), (365, True), (366, False)])
def test_tc04_date_boundaries(days, ok):
    from datetime import timedelta
    f = form(form_date=(TODAY + timedelta(days=days)).isoformat())
    if ok:
        parse_booking(f, TODAY)
    else:
        with pytest.raises(BookingError):
            parse_booking(f, TODAY)


def test_booking_running_past_midnight_is_rejected():
    with pytest.raises(BookingError) as err:
        parse_booking(form(form_time="23:50", form_duration=30), TODAY)
    assert "same day" in err.value.errors["form_duration"]


def test_tc05_script_long_text_and_control_characters():
    with pytest.raises(BookingError):
        parse_booking(form(form_title="<script>alert(1)</script>"), TODAY)
    with pytest.raises(BookingError):
        parse_booking(form(form_comments="x" * 1001), TODAY)
    req = parse_booking(form(form_comments="BP < 120\x07"), TODAY)
    assert req.comments == "BP < 120"
    req = parse_booking(form(form_title="Visit'; DROP TABLE patient_data;--"), TODAY)
    assert "DROP" in req.title  # stored as text through parameters, never executed
