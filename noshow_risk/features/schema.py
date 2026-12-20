"""FeatureVector: exactly nine fields without identifiers (AIR-01)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from noshow_risk.domain import FeatureError

# name -> (type, minimum, maximum)
FIELDS: dict[str, tuple[type, float, float]] = {
    "lead_days": (int, 0, 365),
    "same_day": (int, 0, 1),
    "age": (int, 0, 115),
    "female": (int, 0, 1),
    "weekday": (int, 0, 6),
    "booking_hour": (int, 0, 23),
    "prior_appts": (int, 0, 400),
    "prior_noshows": (int, 0, 400),
    "prior_noshow_rate": (float, -1.0, 1.0),
}
FEATURE_ORDER = tuple(FIELDS)


@dataclass(frozen=True)
class FeatureVector:
    lead_days: int
    same_day: int
    age: int
    female: int
    weekday: int
    booking_hour: int
    prior_appts: int
    prior_noshows: int
    prior_noshow_rate: float

    def __post_init__(self) -> None:
        validate_mapping(asdict(self))

    @classmethod
    def from_mapping(cls, data: dict) -> "FeatureVector":
        validate_mapping(data)
        return cls(**{name: data[name] for name in FEATURE_ORDER})

    def as_list(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_ORDER]

    def as_dict(self) -> dict:
        return asdict(self)


def validate_mapping(data: dict) -> None:
    if not isinstance(data, dict):
        raise FeatureError("features must be an object")
    unknown = set(data) - set(FIELDS)
    if unknown:
        raise FeatureError(f"unknown field(s): {sorted(unknown)}")
    missing = set(FIELDS) - set(data)
    if missing:
        raise FeatureError(f"missing field(s): {sorted(missing)}")
    for name, (kind, low, high) in FIELDS.items():
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FeatureError(f"{name} must be a number")
        if kind is int and float(value) != int(value):
            raise FeatureError(f"{name} must be a whole number")
        if not math.isfinite(float(value)) or not low <= value <= high:
            raise FeatureError(f"{name} out of range [{low}, {high}]")
    if data["prior_noshows"] > data["prior_appts"]:
        raise FeatureError("prior_noshows cannot exceed prior_appts")
    if (data["lead_days"] == 0) != (data["same_day"] == 1):
        raise FeatureError("same_day must match lead_days")
