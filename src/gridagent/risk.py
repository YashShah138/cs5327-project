"""Deterministic risk math. No LLM ever touches these numbers.

Historical-simulation VaR (revised case study, Step 4): each day in the look-back window is
one scenario; its P&L is sum_h volume_h * spread_{h,day}. Replaying whole days preserves
cross-hour dependence and fat tails with no covariance matrix and no normality assumption.

    VaR_95 = -Percentile_5( sum_h volume_h * dP_{h,day} )
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _vector(spreads: pd.DataFrame, volumes: dict[int, float]) -> np.ndarray:
    return np.array([float(volumes.get(int(h), 0.0)) for h in spreads.columns])


def scenario_pnl(spreads: pd.DataFrame, volumes: dict[int, float]) -> pd.Series:
    """Daily P&L ($) of a schedule replayed over every scenario day."""
    return pd.Series(spreads.to_numpy() @ _vector(spreads, volumes), index=spreads.index)


def var_from_pnl(pnl: np.ndarray | pd.Series, confidence: float = config.VAR_CONFIDENCE) -> float:
    return float(-np.percentile(np.asarray(pnl, dtype=float), (1 - confidence) * 100))


def cvar_from_pnl(pnl: np.ndarray | pd.Series, confidence: float = config.VAR_CONFIDENCE) -> float:
    arr = np.asarray(pnl, dtype=float)
    q = np.percentile(arr, (1 - confidence) * 100)
    return float(-arr[arr <= q].mean())


def high_net_load_days(net_load: pd.DataFrame, quantile: float = config.HIGH_NET_LOAD_QUANTILE) -> pd.Index:
    peak = net_load.max(axis=1).dropna()
    if peak.empty:
        return net_load.index
    return peak[peak >= peak.quantile(quantile)].index


def historical_var(
    spreads: pd.DataFrame,
    volumes: dict[int, float],
    var_limit: float,
    confidence: float = config.VAR_CONFIDENCE,
    net_load: pd.DataFrame | None = None,
) -> dict:
    """Full risk diagnostic for one candidate schedule (the MCP tool's payload)."""
    hours = [int(h) for h in spreads.columns]
    vec = _vector(spreads, volumes)
    pnl = scenario_pnl(spreads, volumes)
    var95 = var_from_pnl(pnl, confidence)
    q = np.percentile(pnl, (1 - confidence) * 100)
    tail = spreads[pnl <= q]

    # Average $ contribution of each hour across tail scenarios (negative = drives the loss).
    contrib = {h: float((tail[h] * vec[i]).mean()) for i, h in enumerate(hours)}
    tail_loss = -sum(c for c in contrib.values() if c < 0)
    tail_hours = sorted(
        [h for h, c in contrib.items() if c < 0 and tail_loss > 0 and -c / tail_loss >= 0.20],
        key=lambda h: contrib[h],
    )

    # Expected spread: mean dP over the window's high-net-load days (falls back to all days).
    days = high_net_load_days(net_load) if net_load is not None else spreads.index
    days = spreads.index.intersection(days)
    basis = spreads.loc[days] if len(days) else spreads
    exp_spread = {h: round(float(basis[h].mean()), 2) for h in hours}
    exp_pnl = float(sum(vec[i] * exp_spread[h] for i, h in enumerate(hours)))

    # VaR is positively homogeneous, so a uniform scale s gives VaR(s*x) = s*VaR(x) exactly.
    max_scale = 1.0 if var95 <= 0 else min(1.0, var_limit / var95)
    required_cut = required_cut_pct(spreads, volumes, tail_hours, var_limit, confidence) if var95 > var_limit else 0.0

    return {
        "portfolio_var_95": round(var95, 2) + 0.0,
        "portfolio_cvar_95": round(cvar_from_pnl(pnl, confidence), 2) + 0.0,
        "var_limit": round(float(var_limit), 2),
        "confidence": confidence,
        "expected_pnl": round(exp_pnl, 2),
        "expected_spread_usd_mwh": {f"HE{h}": exp_spread[h] for h in hours},
        "standalone_var_95": {
            f"HE{h}": round(var_from_pnl(spreads[h].to_numpy() * vec[i], confidence), 2) + 0.0
            for i, h in enumerate(hours)
        },
        "tail_contribution_usd": {f"HE{h}": round(c, 2) for h, c in contrib.items()},
        "tail_contribution_hours": tail_hours,
        "max_uniform_scale": round(max_scale, 4),
        "required_cut_pct_if_targeted": required_cut,
        "scenario_days": int(len(spreads)),
        "high_net_load_days": int(len(days)),
        "worst_day": {"date": str(pnl.idxmin()), "pnl": round(float(pnl.min()), 2)},
        "best_day": {"date": str(pnl.idxmax()), "pnl": round(float(pnl.max()), 2)},
        "total_mwh": round(float(vec.sum()), 2),
    }


def required_cut_pct(
    spreads: pd.DataFrame,
    volumes: dict[int, float],
    hours: list[int],
    var_limit: float,
    confidence: float = config.VAR_CONFIDENCE,
) -> float | None:
    """Smallest % cut (1% grid) applied only to ``hours`` that brings VaR within the limit.

    Returns 100.0 if only zeroing them works, None if even that is not enough.
    """
    if not hours:
        return None
    for pct in range(1, 101):
        trial = {h: v * (1 - pct / 100) if h in hours else v for h, v in volumes.items()}
        if var_from_pnl(scenario_pnl(spreads, trial), confidence) <= var_limit:
            return float(pct)
    return None


def monte_carlo_var(
    spreads: pd.DataFrame,
    volumes: dict[int, float],
    confidence: float = config.VAR_CONFIDENCE,
    n_paths: int = 20_000,
    seed: int = 7,
    jump_threshold: float = 100.0,
    min_jump_prob: float = 0.01,
    pareto_alpha: float = 2.0,
) -> dict:
    """Bootstrap + jump Monte Carlo VaR (slides' "dynamic mitigation" edge case).

    Each path resamples one historical day (keeps cross-hour dependence), then adds
    independent per-hour jumps. Jump probability is the window's empirical frequency of
    |dP| > ``jump_threshold`` (floored at ``min_jump_prob`` so a calm window still carries
    tail risk); jump sizes are Pareto-tailed, signs follow the empirical sign mix, and the
    spread is clipped to ERCOT's +-$5,000/MWh offer cap. This simulates paths the static
    look-back never saw.
    """
    rng = np.random.default_rng(seed)
    arr = spreads.to_numpy(dtype=float)
    vec = _vector(spreads, volumes)
    n_days, n_hours = arr.shape

    big = np.abs(arr) > jump_threshold
    p_jump = max(min_jump_prob, float(big.mean()))
    neg_share = float((arr[big] < 0).mean()) if big.any() else 0.5

    base = arr[rng.integers(0, n_days, size=n_paths)]
    hit = rng.random((n_paths, n_hours)) < p_jump
    size = jump_threshold * (1 + rng.pareto(pareto_alpha, (n_paths, n_hours)))
    sign = np.where(rng.random((n_paths, n_hours)) < neg_share, -1.0, 1.0)
    paths = np.clip(base + hit * sign * size, -config.ERCOT_PRICE_CAP, config.ERCOT_PRICE_CAP)
    pnl = paths @ vec
    return {
        "mc_var_95": round(var_from_pnl(pnl, confidence), 2),
        "mc_cvar_95": round(cvar_from_pnl(pnl, confidence), 2),
        "n_paths": n_paths,
        "jump_probability": round(p_jump, 4),
        "negative_jump_share": round(neg_share, 3),
        "seed": seed,
    }
