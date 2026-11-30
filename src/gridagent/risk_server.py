"""Quantitative Risk Tool, exposed as an MCP server (stdio transport).

Run standalone:  python -m gridagent.risk_server
The Risk Auditor agent discovers these tools over MCP and calls them; all math is in
``gridagent.risk`` (NumPy / pandas), so results are deterministic and auditable.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import config, data, risk

server = MCPServer(
    name="quant-risk",
    instructions=(
        "Deterministic risk engine for ERCOT HB_NORTH virtual bids. Use historical_var to "
        "measure a candidate schedule against its VaR limit before judging it."
    ),
)


@lru_cache(maxsize=1)
def _dataset():
    # The server never hits the network: it reads the cache (or synthetic fallback).
    return data.load_dataset(allow_fetch=False)


def _volumes(volumes_mw: dict[str, float]) -> dict[int, float]:
    out = {}
    for k, v in volumes_mw.items():
        hour = int(str(k).upper().removeprefix("HE"))
        if not 1 <= hour <= 24:
            raise ValueError(f"hour out of range: {k}")
        if v < 0:
            raise ValueError(f"negative volume for {k}")
        out[hour] = float(v)
    return out


def _check_node(node: str) -> None:
    if node != config.NODE:
        raise ValueError(f"Only {config.NODE} is supported, got {node!r}")


@server.tool()
def historical_var(
    node: str,
    trade_date: str,
    volumes_mw: dict[str, float],
    var_limit_usd: float,
    window_days: int = config.WINDOW_DAYS,
    confidence: float = config.VAR_CONFIDENCE,
) -> dict[str, Any]:
    """95% historical-simulation VaR of a BUY_DA_SELL_RT virtual schedule.

    Replays each day of the rolling window (days strictly before trade_date) as one
    scenario. Returns portfolio VaR/CVaR, expected spread per hour (mean over high-net-load
    days), expected P&L, per-hour tail contributions, and the max uniform scale that clears
    the limit. volumes_mw maps hour keys like "HE17" to MW.
    """
    _check_node(node)
    vols = _volumes(volumes_mw)
    hours = sorted(vols)
    win = data.spread_window(_dataset(), trade_date, hours, window_days)
    out = risk.historical_var(win.spreads, vols, var_limit_usd, confidence, win.net_load)
    out.update(node=node, trade_date=trade_date, window={"start": win.start, "end": win.end})
    out["data_source"] = str(_dataset()["data_source"].iloc[0])
    return out


@server.tool()
def monte_carlo_var(
    node: str,
    trade_date: str,
    volumes_mw: dict[str, float],
    window_days: int = config.WINDOW_DAYS,
    confidence: float = config.VAR_CONFIDENCE,
    n_paths: int = 20_000,
    seed: int = 7,
) -> dict[str, Any]:
    """Bootstrap + Pareto-jump Monte Carlo VaR (informational stress check, not the limit test)."""
    _check_node(node)
    vols = _volumes(volumes_mw)
    win = data.spread_window(_dataset(), trade_date, sorted(vols), window_days)
    out = risk.monte_carlo_var(win.spreads, vols, confidence, n_paths=n_paths, seed=seed)
    out.update(node=node, trade_date=trade_date)
    return out


@server.tool()
def spread_window_summary(
    node: str, trade_date: str, hours: list[int], window_days: int = config.WINDOW_DAYS
) -> dict[str, Any]:
    """Descriptive statistics of hourly DA-RT spreads ($/MWh) in the look-back window."""
    _check_node(node)
    win = data.spread_window(_dataset(), trade_date, sorted(hours), window_days)
    desc = win.spreads.describe(percentiles=[0.05, 0.5, 0.95]).round(2)
    return {
        "window": {"start": win.start, "end": win.end, "days": win.n_days},
        "stats": {f"HE{h}": desc[h].to_dict() for h in win.spreads.columns},
    }


def main() -> None:
    server.run()  # stdio


if __name__ == "__main__":
    main()
