"""Server-side rendering of the risk panel used on S1, S2 and S5 (FR-02)."""

from __future__ import annotations

from html import escape


def risk_panel(state: dict | None) -> str:
    if not state:
        return '<div class="risk none">No estimate</div>'
    if state["state"] == "EMPTY":
        return (f'<div class="risk empty">Not enough history: {state["completed"]} of 3,000 '
                "completed visits. No estimate is shown.</div>")
    if state["state"] == "NO_ESTIMATE":
        return '<div class="risk none">No estimate: normal reminder process.</div>'
    rec = state["record"]
    band = escape(rec["band"].title())
    if rec["source"] == "AI":
        res = state["result"]
        return (f'<div class="risk ai"><span class="label">AI</span> {band} risk '
                f'({rec["score"]:.2f}, likely {res.low:.2f} to {res.high:.2f}); '
                f'confidence {rec["confidence"]:.2f}; model {escape(rec["model_version"])}'
                + (' <em>Needs review</em>' if rec["needs_review"] else "") + "</div>")
    notice = ("AI unavailable: showing a rule-based estimate. "
              if rec["source"] == "RULE_FALLBACK" else "")
    return (f'<div class="risk rule"><span class="label">Rule</span> {notice}{band} risk '
            f'({rec["score"]:.2f})' + (' <em>Needs review</em>' if rec["needs_review"] else "")
            + "</div>")
