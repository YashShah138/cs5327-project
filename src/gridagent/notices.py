"""Operator notices.

The case-study scenario uses the synthetic notice from the revised case study verbatim.
For backtest days, real historical ERCOT notices are not available through gridstatus, so a
templated notice is generated from that day's own look-ahead-free features (D-1 persistence
load forecast, modeled solar, trailing-window percentile). Generated notices are labelled.
"""

from __future__ import annotations

CASE_STUDY_NOTICE = (
    "OPERATING CONDITION NOTICE: High temperatures are driving forecasted reserves below 3,000 MW "
    "between 16:00 and 20:00 CDT. A 1,200 MW thermal generation forced outage has been reported in "
    "the North Zone."
)

CASE_STUDY_REQUEST = (
    "Analyze the DAM vs. RTM spread risk for September 21, 2026, given an afternoon ERCOT conservation "
    "appeal and high projected net load ramp. Formulate a compliant virtual bidding schedule for Hours "
    "Ending 17 to 20 with a maximum portfolio 95% Historical Value-at-Risk (VaR) of $50,000."
)

TIGHT_PCT = 85.0  # peak net-load percentile at or above which a tight-conditions notice is issued
WATCH_PCT = 60.0


def request_for(date: str, hours: list[int], var_limit: float) -> str:
    return (
        f"Analyze the DAM vs. RTM spread risk for {date} at ERCOT HB_NORTH. Formulate a compliant virtual "
        f"bidding schedule for Hours Ending {min(hours)} to {max(hours)} with a maximum portfolio 95% "
        f"Historical Value-at-Risk (VaR) of ${var_limit:,.0f}."
    )


def generate_notice(features: dict, hours: list[int]) -> str:
    """Deterministic notice text from day features (never uses day-D actuals)."""
    pct = features.get("peak_net_load_percentile_vs_window")
    peak = features.get("peak_net_load_forecast_mw")
    ramp = features.get("net_load_change_over_target_window_mw")
    window = f"{min(hours) - 1:02d}:00 and {max(hours):02d}:00 CDT"
    if pct is None or peak is None:
        return "ERCOT MARKET NOTICE: Normal operations. No operating condition notices are in effect. [generated]"
    ramp_txt = f" Net load is forecast to change by {ramp:+,.0f} MW across the evening window." if ramp else ""
    if pct >= TIGHT_PCT:
        return (
            "OPERATING CONDITION NOTICE: High temperatures are driving forecasted net load to "
            f"{peak:,.0f} MW between {window}, near the top of recent levels ({pct:.0f}th percentile of the "
            f"trailing window). Reserves are expected to tighten as solar output declines.{ramp_txt} "
            "Conservation is requested. [generated]"
        )
    if pct >= WATCH_PCT:
        return (
            f"ERCOT WEATHER WATCH: Above-normal demand expected; peak net load forecast {peak:,.0f} MW "
            f"({pct:.0f}th percentile of the trailing window). No emergency conditions anticipated.{ramp_txt} "
            "[generated]"
        )
    return (
        f"ERCOT MARKET NOTICE: Normal operations expected. Peak net load forecast {peak:,.0f} MW "
        f"({pct:.0f}th percentile of the trailing window). No operating condition notices in effect. [generated]"
    )
