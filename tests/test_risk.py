"""Property checks on the deterministic VaR math (fixed spreads, no LLM).

These check the percentile definition, positive homogeneity, the uniform scale that lands on
the limit, that the high-volatility hour drives the tail and its cut is the smallest that
clears the limit, the zero and already-compliant schedules, CVaR being at least VaR, and a
seeded Monte Carlo that repeats and floors the jump probability.
"""

import numpy as np
import pandas as pd
import pytest

from gridagent import risk


@pytest.fixture
def spreads():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({17: rng.normal(0, 10, 100), 18: rng.normal(0, 10, 100), 19: rng.normal(0, 60, 100)})
    df.index = [f"2026-06-{i:03d}" for i in range(100)]
    return df


def test_var_matches_definition(spreads):
    vols = {17: 50, 18: 35, 19: 35}
    pnl = spreads.to_numpy() @ np.array([50, 35, 35])
    assert risk.var_from_pnl(risk.scenario_pnl(spreads, vols)) == pytest.approx(-np.percentile(pnl, 5))


def test_var_positive_homogeneity(spreads):
    v = {17: 10, 18: 10, 19: 10}
    base = risk.var_from_pnl(risk.scenario_pnl(spreads, v))
    double = risk.var_from_pnl(risk.scenario_pnl(spreads, {h: 2 * x for h, x in v.items()}))
    assert double == pytest.approx(2 * base)


def test_max_uniform_scale_clears_limit(spreads):
    v = {17: 50, 18: 50, 19: 50}
    d = risk.historical_var(spreads, v, var_limit=1000)
    assert d["portfolio_var_95"] > 1000
    s = d["max_uniform_scale"]
    scaled = risk.var_from_pnl(risk.scenario_pnl(spreads, {h: x * s for h, x in v.items()}))
    assert scaled == pytest.approx(1000, rel=1e-3)


def test_tail_hours_and_required_cut(spreads):
    v = {17: 50, 18: 50, 19: 50}
    d = risk.historical_var(spreads, v, var_limit=1500)
    assert 19 in d["tail_contribution_hours"]  # the high-volatility hour drives the tail
    pct = d["required_cut_pct_if_targeted"]
    hours = d["tail_contribution_hours"]
    cut = {h: x * (1 - pct / 100) if h in hours else x for h, x in v.items()}
    assert risk.var_from_pnl(risk.scenario_pnl(spreads, cut)) <= 1500
    if pct > 1:
        less = {h: x * (1 - (pct - 1) / 100) if h in hours else x for h, x in v.items()}
        assert risk.var_from_pnl(risk.scenario_pnl(spreads, less)) > 1500


def test_no_cut_needed_when_compliant(spreads):
    d = risk.historical_var(spreads, {17: 1, 18: 1, 19: 1}, var_limit=1e9)
    assert d["max_uniform_scale"] == 1.0 and d["required_cut_pct_if_targeted"] == 0.0


def test_zero_schedule_has_zero_var(spreads):
    d = risk.historical_var(spreads, {17: 0, 18: 0, 19: 0}, var_limit=1)
    assert d["portfolio_var_95"] == 0 and d["expected_pnl"] == 0


def test_cvar_at_least_var(spreads):
    pnl = risk.scenario_pnl(spreads, {17: 50, 18: 50, 19: 50})
    assert risk.cvar_from_pnl(pnl) >= risk.var_from_pnl(pnl)


def test_monte_carlo_deterministic_and_capped(spreads):
    v = {17: 50, 18: 50, 19: 50}
    a, b = risk.monte_carlo_var(spreads, v, seed=3), risk.monte_carlo_var(spreads, v, seed=3)
    assert a == b
    assert a["jump_probability"] >= 0.01
    assert a["mc_cvar_95"] >= a["mc_var_95"]
