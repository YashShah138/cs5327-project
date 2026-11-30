"""14-day historical holdout backtest of the full agentic pipeline.

For each operating day D the agents see only look-ahead-free inputs (D-1 persistence load,
modeled solar, D-1 DA curve, a notice generated from those features) and the risk tool uses
the 90 days strictly before D. The final schedule is then settled against D's realized
HB_NORTH spreads: PnL_D = sum_h MW_h * (RT_h - DA_h).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, notices, risk
from .graph import run_pipeline
from .llm import LLM, check_ollama
from .risk_client import RiskToolClient

log = logging.getLogger(__name__)


def _metrics(pnl: pd.Series) -> dict:
    std = float(pnl.std(ddof=1)) if len(pnl) > 1 else 0.0
    mean = float(pnl.mean())
    sharpe = mean / std if std > 0 else None
    cum = pnl.cumsum()
    return {
        "cumulative_pnl": round(float(pnl.sum()), 2),
        "mean_daily_pnl": round(mean, 2),
        "std_daily_pnl": round(std, 2),
        "sharpe_daily": None if sharpe is None else round(sharpe, 3),
        "sharpe_annualized": None if sharpe is None else round(sharpe * math.sqrt(365), 3),
        "max_drawdown": round(float((cum - cum.cummax()).min()), 2),
        "hit_rate": round(float((pnl[pnl != 0] > 0).mean()), 3) if (pnl != 0).any() else None,
    }


def run_backtest(
    start: str = config.BACKTEST_START,
    end: str = config.BACKTEST_END,
    hours: list[int] = config.SCENARIO_HOURS,
    var_limit: float = config.SCENARIO_VAR_LIMIT,
    out_dir: Path | None = None,
    progress=print,
) -> dict:
    out_dir = Path(out_dir or config.OUTPUT_DIR / "backtest")
    out_dir.mkdir(parents=True, exist_ok=True)
    check_ollama()
    llm, client, ds = LLM(), RiskToolClient(), data.load_dataset()

    rows = []
    for day in pd.date_range(start, end, freq="D").strftime("%Y-%m-%d"):
        progress(f"\n=== {day} ===")
        realized = data.realized_spreads(ds, day, hours)
        if len(realized) != len(hours):
            progress(f"skip {day}: realized spreads unavailable")
            continue
        try:
            state = run_pipeline(
                request=notices.request_for(day, hours, var_limit), notice=None,
                out_dir=out_dir / day, progress=progress, llm=llm, risk_client=client, dataset=ds,
            )
            status, err = state["status"], None
            vols = {b["hour"]: b["volume_mw"] for b in state["schedule"]["bids"]}
            summ = state["outputs"]["summary"]
            var95, cycles, checks = summ["var_95"], summ["reflection_cycles_used"], summ["risk_checks"]
            confidence = state["thesis"]["confidence"]
        except Exception as exc:  # an agent failure on one day must not sink the backtest
            log.exception("pipeline failed on %s", day)
            status, err, vols, var95, cycles, checks, confidence = "ERROR", str(exc), {h: 0.0 for h in hours}, 0.0, None, None, None

        win = data.spread_window(ds, day, hours)
        naive = {h: config.MAX_VOLUME_MW for h in hours}
        naive_var = risk.var_from_pnl(risk.scenario_pnl(win.spreads, naive))
        pnl = sum(vols.get(h, 0.0) * realized[h] for h in hours)
        rows.append({
            "date": day, "status": status, "confidence": confidence,
            **{f"mw_HE{h}": vols.get(h, 0.0) for h in hours},
            **{f"spread_HE{h}": round(realized[h], 2) for h in hours},
            "var_95": var95, "var_limit": var_limit, "compliant": bool(var95 <= var_limit),
            "risk_checks": checks, "reflection_cycles": cycles,
            "realized_pnl": round(pnl, 2),
            "naive_50mw_pnl": round(sum(naive[h] * realized[h] for h in hours), 2),
            "naive_50mw_var_95": round(naive_var, 2), "naive_compliant": bool(naive_var <= var_limit),
            "var_exception": bool(pnl < -var95) if var95 > 0 else False,
            "error": err,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "backtest_results.csv", index=False)
    summary = {
        "node": config.NODE, "start": start, "end": end, "hours": hours, "var_limit": var_limit,
        "days": int(len(df)), "days_traded": int((df[[f"mw_HE{h}" for h in hours]].sum(axis=1) > 0).sum()),
        "errors": int((df["status"] == "ERROR").sum()),
        "fail_safe_days": int((df["status"] == "FAIL_SAFE").sum()),
        "risk_limit_compliance_pct": round(100 * float(df["compliant"].mean()), 1),
        "var_exceptions": int(df["var_exception"].sum()),
        "avg_reflection_cycles": None if df["reflection_cycles"].isna().all() else round(float(df["reflection_cycles"].mean()), 2),
        "agent": _metrics(df["realized_pnl"]),
        "benchmark_naive_50mw_all_hours": {**_metrics(df["naive_50mw_pnl"]),
                                           "risk_limit_compliance_pct": round(100 * float(df["naive_compliant"].mean()), 1)},
        "benchmark_flat": _metrics(pd.Series(np.zeros(len(df)))),
        "model": config.OLLAMA_MODEL, "data_source": str(ds["data_source"].iloc[0]), "notices": "generated",
    }
    (out_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    progress("\n" + json.dumps(summary, indent=1))
    return summary
