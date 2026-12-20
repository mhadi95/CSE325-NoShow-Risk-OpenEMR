"""The only file that names concrete providers. RISK_PROVIDER selects one."""

from __future__ import annotations

import os

from noshow_risk.predictors.fallback import FallbackPredictor
from noshow_risk.predictors.rules import RulePredictor


def make_primary(provider: str | None = None, **kwargs):
    provider = provider or os.environ.get("RISK_PROVIDER", "local")
    if provider == "local":
        from noshow_risk.predictors.local import LocalModelPredictor
        return LocalModelPredictor(**kwargs)
    if provider == "http":
        from noshow_risk.predictors.http import HttpPredictor
        return HttpPredictor(url=kwargs.get("url") or os.environ["RISK_SERVICE_URL"],
                             token=kwargs.get("token") or os.environ["RISK_SERVICE_TOKEN"],
                             timeout_ms=kwargs.get("timeout_ms", 800))
    if provider == "rules":
        return RulePredictor()
    if provider == "stub":
        from noshow_risk.predictors.stub import StubPredictor
        return StubPredictor(**kwargs)
    raise ValueError(f"unknown RISK_PROVIDER {provider!r}")


def make_scorer(primary, approved_versions) -> FallbackPredictor:
    return FallbackPredictor(primary, RulePredictor(), approved_versions)


def register(dispatcher, listener) -> None:
    """One registration line attaches the module to the booking workflow."""
    dispatcher.add_listener("AppointmentSetEvent", listener)
