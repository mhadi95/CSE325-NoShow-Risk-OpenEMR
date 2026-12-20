"""Turn the public dataset into the nine OpenEMR features (used by training and evaluation).

History counts only visits that took place before the booking day (correction of A1, A3 Section 6.1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from noshow_risk.features.schema import FEATURE_ORDER

DATA = Path(__file__).resolve().parents[2] / "data" / "noshow.csv"


def load_raw(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"], utc=True)
    df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"], utc=True)
    df["visit_day"] = df["AppointmentDay"].dt.normalize().dt.tz_localize(None)
    df["booking_day"] = df["ScheduledDay"].dt.normalize().dt.tz_localize(None)
    df["lead_days"] = (df["visit_day"] - df["booking_day"]).dt.days
    df = df[(df["lead_days"] >= 0) & (df["Age"] >= 0)].copy()
    df["y"] = (df["No-show"] == "Yes").astype(int)
    return df.sort_values(["visit_day", "ScheduledDay", "AppointmentID"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the nine features. History = visits strictly before the booking day."""
    df = df.copy()
    visits = df[["PatientId", "visit_day", "y"]].sort_values(["PatientId", "visit_day"])
    per_day = visits.groupby(["PatientId", "visit_day"])["y"].agg(["count", "sum"]).reset_index()
    per_day["cum_n"] = per_day.groupby("PatientId")["count"].cumsum()
    per_day["cum_y"] = per_day.groupby("PatientId")["sum"].cumsum()
    # For each appointment: totals of visit days < booking_day
    left = df[["PatientId", "booking_day"]].reset_index().rename(columns={"index": "row"})
    left = left.sort_values("booking_day")
    right = per_day.rename(columns={"visit_day": "key_day"}).sort_values("key_day")
    right["key_day"] = right["key_day"] + pd.Timedelta(days=1)  # strictly before booking day
    merged = pd.merge_asof(left, right[["PatientId", "key_day", "cum_n", "cum_y"]],
                           left_on="booking_day", right_on="key_day", by="PatientId",
                           direction="backward")
    merged = merged.set_index("row").sort_index()
    df["prior_appts"] = merged["cum_n"].fillna(0).astype(int).clip(upper=400)
    df["prior_noshows"] = merged["cum_y"].fillna(0).astype(int).clip(upper=400)
    df["prior_noshow_rate"] = np.where(df["prior_appts"] > 0,
                                       df["prior_noshows"] / df["prior_appts"].clip(lower=1), -1.0)
    df["same_day"] = (df["lead_days"] == 0).astype(int)
    df["age"] = df["Age"].clip(upper=115).astype(int)
    df["female"] = (df["Gender"] == "F").astype(int)
    df["weekday"] = df["AppointmentDay"].dt.weekday.astype(int)
    df["booking_hour"] = df["ScheduledDay"].dt.hour.astype(int)
    df["lead_days"] = df["lead_days"].clip(upper=365).astype(int)
    return df


def load_features(path: Path = DATA) -> pd.DataFrame:
    return add_features(load_raw(path))


def split(df: pd.DataFrame):
    """Fixed split by visit day, as in A3 Table 03-14."""
    train = df[df["visit_day"] <= "2016-05-12"]
    val = df[(df["visit_day"] >= "2016-05-13") & (df["visit_day"] <= "2016-05-19")]
    test = df[df["visit_day"] >= "2016-05-20"]
    return train, val, test


def matrix(df: pd.DataFrame) -> np.ndarray:
    return df[list(FEATURE_ORDER)].to_numpy(dtype=float)
