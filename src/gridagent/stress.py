"""Edge-case stress tests from the slides (deterministic; no LLM).

1. VaR blind spots      - historical VaR vs CVaR vs bootstrap+jump Monte Carlo VaR.
2. Static data window   - a calm spring window vs the summer window for the same schedule.
3. Black-swan shocks    - price paths outside history: RT at the $5,000 cap, and a DA scarcity
                          premium that collapses in real time (the loss case for virtual demand).
4. VaR exceptions       - how often realized daily P&L breached the ex-ante VaR in 2026.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from . import config, data, risk


def _load_schedule(path: Path | None) -> dict[int, float]:
    path = path or config.OUTPUT_DIR / "scenario" / "recommended_bids.csv"
    if path.exists():
        with path.open() as f:
            return {int(r["hour"]): float(r["volume_mw"]) for r in csv.DictReader(f)}
    return {17: 50.0, 18: 50.0, 19: 50.0, 20: 0.0}


def run_stress(
    trade_date: str = config.SCENARIO_DATE,
    schedule_csv: Path | None = None,
    var_limit: float = config.SCENARIO_VAR_LIMIT,
    out_dir: Path | None = None,
) -> dict:
    out_dir = Path(out_dir or config.OUTPUT_DIR / "stress")
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = data.load_dataset()
    vols = _load_schedule(schedule_csv)
    hours = sorted(vols)
    active = [h for h in hours if vols[h] > 0]
    mwh = sum(vols.values())

    # 1. Blind spots ------------------------------------------------------------------
    win = data.spread_window(ds, trade_date, hours)
    hist = risk.historical_var(win.spreads, vols, var_limit, net_load=win.net_load)
    mc = risk.monte_carlo_var(win.spreads, vols)
    blind = {
        "historical_var_95": hist["portfolio_var_95"],
        "historical_cvar_95": hist["portfolio_cvar_95"],
        "monte_carlo_var_95": mc["mc_var_95"],
        "monte_carlo_cvar_95": mc["mc_cvar_95"],
        "mc_jump_probability": mc["jump_probability"],
        "mc_to_hist_ratio": round(mc["mc_var_95"] / hist["portfolio_var_95"], 3) if hist["portfolio_var_95"] > 0 else None,
    }

    # 2. Static window ----------------------------------------------------------------
    spring = data.spread_window(ds, "2026-05-31", hours)  # Mar 2 - May 30
    spring_var = risk.var_from_pnl(risk.scenario_pnl(spring.spreads, vols))
    summer_pnl = risk.scenario_pnl(win.spreads, vols)
    static = {
        "spring_window": f"{spring.start}..{spring.end}",
        "summer_window": f"{win.start}..{win.end}",
        "spring_var_95": round(spring_var, 2),
        "summer_var_95": hist["portfolio_var_95"],
        "summer_days_breaching_spring_var": int((summer_pnl < -spring_var).sum()),
        "summer_days": int(len(summer_pnl)),
        "summer_worst_day_loss": round(float(-summer_pnl.min()), 2),
    }

    # 3. Black swans ------------------------------------------------------------------
    mean_da = ds[(ds["date"] >= win.start) & (ds["date"] <= win.end) & ds["he"].isin(hours)].groupby("he")["da_price"].mean()
    year = ds[ds["he"].isin(hours)]
    worst_spread = year.groupby("he")["spread"].min()
    shocks = {
        "rt_at_cap_5000": {h: config.ERCOT_PRICE_CAP - float(mean_da[h]) for h in active},
        "da_premium_collapse_2000_to_50": {h: 50.0 - 2000.0 for h in active},
        "worst_2026_spread_per_hour_combined": {h: float(worst_spread[h]) for h in active},
    }
    swans = {}
    for name, sp in shocks.items():
        pnl = sum(vols[h] * sp[h] for h in active)
        swans[name] = {
            "spread_usd_mwh": {f"HE{h}": round(v, 2) for h, v in sp.items()},
            "pnl": round(pnl, 2),
            "loss_vs_historical_var": round(-pnl / hist["portfolio_var_95"], 2) if pnl < 0 and hist["portfolio_var_95"] > 0 else None,
            "breaches_limit": bool(-pnl > var_limit),
        }

    # 4. VaR exceptions across 2026 (rolling ex-ante VaR, realized next-day P&L) --------
    days = sorted(ds["date"].unique())
    exc, n = 0, 0
    for d in days:
        if d < "2026-04-01":
            continue
        try:
            w = data.spread_window(ds, d, hours)
        except ValueError:
            continue
        real = data.realized_spreads(ds, d, hours)
        if len(real) != len(hours):
            continue
        v = risk.var_from_pnl(risk.scenario_pnl(w.spreads, vols))
        n += 1
        exc += int(sum(vols[h] * real[h] for h in hours) < -v)
    exceptions = {"days": n, "exceptions": exc, "exception_rate": round(exc / n, 4) if n else None, "expected_rate": 0.05}

    report = {
        "trade_date": trade_date, "schedule_mw": {f"HE{h}": vols[h] for h in hours}, "total_mwh": mwh,
        "var_limit": var_limit, "var_blind_spots": blind, "static_window": static,
        "black_swans": swans, "var_backtest_exceptions": exceptions,
    }
    (out_dir / "stress_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "stress_report.md").write_text(_markdown(report))
    return report


def _markdown(r: dict) -> str:
    b, s, e = r["var_blind_spots"], r["static_window"], r["var_backtest_exceptions"]
    lines = [
        f"# Stress report - HB_NORTH {r['trade_date']}",
        "",
        f"Schedule: {', '.join(f'{k} {v:g} MW' for k, v in r['schedule_mw'].items())} (limit ${r['var_limit']:,.0f})",
        "",
        "## VaR blind spots",
        f"- Historical VaR95 ${b['historical_var_95']:,.2f}, CVaR95 ${b['historical_cvar_95']:,.2f}",
        f"- Monte Carlo (bootstrap + Pareto jumps, p_jump={b['mc_jump_probability']}) VaR95 ${b['monte_carlo_var_95']:,.2f}, "
        f"CVaR95 ${b['monte_carlo_cvar_95']:,.2f} (x{b['mc_to_hist_ratio']} historical)",
        "",
        "## Static data window",
        f"- Spring window {s['spring_window']}: VaR95 ${s['spring_var_95']:,.2f}",
        f"- Summer window {s['summer_window']}: VaR95 ${s['summer_var_95']:,.2f}",
        f"- {s['summer_days_breaching_spring_var']}/{s['summer_days']} summer days lost more than the spring VaR; "
        f"worst summer day loss ${s['summer_worst_day_loss']:,.2f}",
        "",
        "## Black-swan shocks",
        "| Shock | P&L | Loss / hist VaR | Breaches limit |",
        "|---|---:|---:|---|",
    ]
    for k, v in r["black_swans"].items():
        ratio = "-" if v["loss_vs_historical_var"] is None else f"{v['loss_vs_historical_var']}x"
        lines.append(f"| {k} | ${v['pnl']:,.2f} | {ratio} | {v['breaches_limit']} |")
    lines += [
        "",
        "## VaR exceptions (Apr-Nov 2026, this schedule held every day)",
        f"- {e['exceptions']} exceptions in {e['days']} days (rate {e['exception_rate']}, expected {e['expected_rate']})",
        "",
    ]
    return "\n".join(lines)
