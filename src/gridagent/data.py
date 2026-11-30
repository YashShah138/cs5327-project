"""Market data layer: fetch real ERCOT data via gridstatus, cache it as CSV, fall back to
a clearly-labelled synthetic dataset only when the network fetch fails and no cache exists.

Dataset schema (one row per operating date x hour-ending):
    date, he, da_price, rt_price, spread, load_mw, north_load_mw, solar_mw,
    data_source, solar_source

* Prices: ERCOT historical DAM / RTM settlement point prices for HB_NORTH (annual files).
  RT 15-minute SPPs are averaged into hourly values.
* Load: ERCOT post-settlement hourly load (actuals). The *forecast* the agents see for day D
  is a persistence forecast (day D-1 actuals), so the backtest never peeks at day D.
* Solar: historical ERCOT solar is not available through gridstatus without ERCOT API
  credentials, so solar is a deterministic clear-sky model (``solar_source = "modeled"``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

CACHE_FILE = "hb_north_hourly.csv"
SYNTHETIC_FILE = "hb_north_hourly_synthetic.csv"
COLUMNS = [
    "date", "he", "da_price", "rt_price", "spread", "load_mw", "north_load_mw",
    "solar_mw", "data_source", "solar_source",
]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _to_date_he(ts: pd.Series) -> pd.DataFrame:
    """Map tz-aware interval starts to (operating date, hour ending), DST-safe."""
    t = ts.dt.tz_convert("UTC").dt.floor("h").dt.tz_convert(config.TIMEZONE)
    return pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "he": t.dt.hour + 1})


def _hourly_mean(df: pd.DataFrame, value_col: str, name: str) -> pd.Series:
    df = df.reset_index(drop=True)
    keys = _to_date_he(df["Interval Start"])
    keys[name] = pd.to_numeric(df[value_col], errors="coerce").to_numpy()
    return keys.groupby(["date", "he"])[name].mean()


def modeled_solar_mw(day: str | Date, he: int) -> float:
    """Clear-sky ERCOT-wide solar output (MW) for an hour ending, ~32.8 deg N.

    Day length and solar noon follow simple astronomical approximations; peak output scales
    with season. Deterministic and documented as modeled data.
    """
    d = pd.Timestamp(day)
    doy = d.dayofyear
    day_len = 12.0 + 1.9 * math.sin(2 * math.pi * (doy - 80) / 365.0)
    is_dst = bool(pd.Timestamp(d.date()).tz_localize(config.TIMEZONE).dst())
    solar_noon = 13.5 if is_dst else 12.5  # local clock time
    sunrise = solar_noon - day_len / 2
    t = he - 0.5  # midpoint of the hour
    if not (sunrise < t < sunrise + day_len):
        return 0.0
    peak = 30_000.0 * (0.80 + 0.20 * math.sin(2 * math.pi * (doy - 80) / 365.0))
    return round(peak * math.sin(math.pi * (t - sunrise) / day_len) ** 1.3, 1)


# --------------------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------------------
def fetch_real(year: int = config.DATA_YEAR) -> pd.DataFrame:
    """Download DAM + RTM SPPs and post-settlement load for ``year`` via gridstatus."""
    import gridstatus  # imported lazily: slow import, only needed for fetching

    ercot = gridstatus.Ercot()
    log.info("Fetching ERCOT DAM SPPs %s", year)
    dam = ercot.get_dam_spp(year)
    log.info("Fetching ERCOT RTM SPPs %s", year)
    rtm = ercot.get_rtm_spp(year)
    dam = dam[dam["Location"] == config.NODE].reset_index(drop=True)
    rtm = rtm[rtm["Location"] == config.NODE].reset_index(drop=True)
    if dam.empty or rtm.empty:
        raise RuntimeError(f"No {config.NODE} prices returned for {year}")

    prices = pd.concat(
        [_hourly_mean(dam, "SPP", "da_price"), _hourly_mean(rtm, "SPP", "rt_price")], axis=1
    ).dropna()

    try:
        log.info("Fetching ERCOT post-settlement hourly load %s", year)
        load = ercot.get_hourly_load_post_settlements(f"{year}-01-01").reset_index(drop=True)
        load["north_load"] = load["North"] + load["North Central"]
        loads = pd.concat(
            [_hourly_mean(load, "ERCOT", "load_mw"), _hourly_mean(load, "north_load", "north_load_mw")],
            axis=1,
        )
        df = prices.join(loads, how="left")
    except Exception as exc:  # load is context, prices are essential
        log.warning("Load fetch failed (%s); load columns left empty", exc)
        df = prices.assign(load_mw=np.nan, north_load_mw=np.nan)

    df = df.reset_index()
    df["spread"] = df["rt_price"] - df["da_price"]
    df["solar_mw"] = [modeled_solar_mw(d, h) for d, h in zip(df["date"], df["he"])]
    df["data_source"] = "gridstatus:ercot"
    df["solar_source"] = "modeled"
    return df[COLUMNS].sort_values(["date", "he"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Synthetic fallback (same schema, flagged data_source="synthetic")
# --------------------------------------------------------------------------------------
def synthetic_dataset(year: int = config.DATA_YEAR, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(f"{year}-01-01", f"{year}-11-28", freq="D")
    rows = []
    for d in days:
        doy = d.dayofyear
        summer = max(0.0, math.sin(2 * math.pi * (doy - 110) / 365.0))
        heat = rng.normal(0, 1)
        for he in range(1, 25):
            diurnal = math.sin(math.pi * max(0, he - 6) / 18) if he > 6 else 0.0
            load = 42_000 + 25_000 * summer * diurnal + 6_000 * diurnal + 2_500 * heat + rng.normal(0, 800)
            solar = modeled_solar_mw(d, he)
            net = load - solar
            da = max(config.ERCOT_PRICE_FLOOR, 18 + 0.0012 * max(0, net - 35_000) + rng.normal(0, 4))
            spike = rng.random() < 0.02 * (1 + 3 * summer) * (1 if 16 <= he <= 21 else 0.2)
            rt = da + rng.standard_t(3) * 8 - 3
            if spike:
                rt += rng.pareto(1.8) * 120
            rt = float(np.clip(rt, config.ERCOT_PRICE_FLOOR, config.ERCOT_PRICE_CAP))
            rows.append(dict(
                date=d.strftime("%Y-%m-%d"), he=he, da_price=round(da, 2), rt_price=round(rt, 2),
                spread=round(rt - da, 2), load_mw=round(load, 1), north_load_mw=round(load * 0.33, 1),
                solar_mw=solar, data_source="synthetic", solar_source="modeled",
            ))
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------------------------
# Cache-aware loader
# --------------------------------------------------------------------------------------
def load_dataset(refresh: bool = False, allow_fetch: bool = True) -> pd.DataFrame:
    """Return the hourly dataset: cache -> gridstatus fetch -> synthetic fallback."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = config.DATA_DIR / CACHE_FILE
    synth = config.DATA_DIR / SYNTHETIC_FILE

    if cache.exists() and not refresh:
        return pd.read_csv(cache, dtype={"date": str})
    if allow_fetch:
        try:
            df = fetch_real()
            df.to_csv(cache, index=False)
            log.info("Cached %d rows to %s", len(df), cache)
            return df
        except Exception as exc:
            log.warning("gridstatus fetch failed: %s", exc)
            if cache.exists():
                log.warning("Using existing cache %s", cache)
                return pd.read_csv(cache, dtype={"date": str})
    if synth.exists():
        log.warning("Using SYNTHETIC dataset %s", synth)
        return pd.read_csv(synth, dtype={"date": str})
    log.warning("No real data available; generating SYNTHETIC dataset at %s", synth)
    df = synthetic_dataset()
    df.to_csv(synth, index=False)
    return df


# --------------------------------------------------------------------------------------
# Views used by the risk tool and the agents
# --------------------------------------------------------------------------------------
def _shift(day: str, n: int) -> str:
    return (pd.Timestamp(day) + timedelta(days=n)).strftime("%Y-%m-%d")


@dataclass
class SpreadWindow:
    spreads: pd.DataFrame  # index = date (str), columns = hours, values = $/MWh
    net_load: pd.DataFrame  # same shape: load_mw - solar_mw
    start: str
    end: str

    @property
    def n_days(self) -> int:
        return len(self.spreads)


def spread_window(
    ds: pd.DataFrame, trade_date: str, hours: list[int], window_days: int = config.WINDOW_DAYS
) -> SpreadWindow:
    """Daily spread scenarios for the ``window_days`` calendar days strictly before trade_date."""
    start, end = _shift(trade_date, -window_days), _shift(trade_date, -1)
    sub = ds[(ds["date"] >= start) & (ds["date"] <= end) & (ds["he"].isin(hours))].copy()
    sub["net_load"] = sub["load_mw"] - sub["solar_mw"]
    spreads = sub.pivot_table(index="date", columns="he", values="spread").reindex(columns=hours)
    spreads = spreads.dropna()
    net = sub.pivot_table(index="date", columns="he", values="net_load").reindex(columns=hours)
    net = net.reindex(spreads.index)
    if spreads.empty:
        raise ValueError(f"No spread history before {trade_date} for hours {hours}")
    return SpreadWindow(spreads=spreads, net_load=net, start=start, end=end)


def realized_spreads(ds: pd.DataFrame, trade_date: str, hours: list[int]) -> dict[int, float]:
    sub = ds[(ds["date"] == trade_date) & (ds["he"].isin(hours))]
    return {int(r.he): float(r.spread) for r in sub.itertuples()}


def day_features(
    ds: pd.DataFrame, trade_date: str, hours: list[int], window_days: int = config.WINDOW_DAYS
) -> dict:
    """Structured, look-ahead-free inputs for the Market Analyst for operating day ``trade_date``.

    Load forecast = persistence (D-1 actuals). Solar = modeled clear-sky profile for day D.
    DA curve = D-1 cleared DAM prices (the D curve is not known when virtual bids are due).
    """
    prev = _shift(trade_date, -1)
    span = list(range(max(1, min(hours) - 2), min(24, max(hours) + 1) + 1))
    d1 = ds[ds["date"] == prev].set_index("he")
    if d1.empty:
        raise ValueError(f"No data for {prev} (needed for D-1 persistence forecast)")

    rows = []
    for he in span:
        load = float(d1.at[he, "load_mw"]) if he in d1.index and pd.notna(d1.at[he, "load_mw"]) else None
        solar = modeled_solar_mw(trade_date, he)
        rows.append({
            "hour_ending": he,
            "load_forecast_mw": None if load is None else round(load),
            "solar_forecast_mw": round(solar),
            "net_load_forecast_mw": None if load is None else round(load - solar),
            "prev_day_da_price": round(float(d1.at[he, "da_price"]), 2) if he in d1.index else None,
        })

    win = spread_window(ds, trade_date, hours, window_days)
    hist = ds[(ds["date"] >= win.start) & (ds["date"] <= win.end) & ds["he"].isin(hours)]
    hist_peak_net = (hist["load_mw"] - hist["solar_mw"]).groupby(hist["date"]).max().dropna()
    target_rows = [r for r in rows if r["hour_ending"] in hours and r["net_load_forecast_mw"] is not None]
    peak_net = max((r["net_load_forecast_mw"] for r in target_rows), default=None)
    pct = None
    if peak_net is not None and len(hist_peak_net):
        pct = round(float((hist_peak_net < peak_net).mean() * 100), 1)

    ramp = None
    by_he = {r["hour_ending"]: r for r in rows}
    lo, hi = min(hours) - 1, max(hours)
    if lo in by_he and hi in by_he and by_he[lo]["net_load_forecast_mw"] and by_he[hi]["net_load_forecast_mw"]:
        ramp = by_he[hi]["net_load_forecast_mw"] - by_he[lo]["net_load_forecast_mw"]

    prev_rt = ds[(ds["date"] == prev) & ds["he"].isin(hours)]
    return {
        "operating_date": trade_date,
        "hourly_forecast": rows,
        "peak_net_load_forecast_mw": peak_net,
        "peak_net_load_percentile_vs_window": pct,
        "net_load_change_over_target_window_mw": ramp,
        "prev_day_max_spread_target_hours": round(float(prev_rt["spread"].max()), 2) if len(prev_rt) else None,
        "window": {"start": win.start, "end": win.end, "days": win.n_days},
        "forecast_method": "load: D-1 persistence; solar: modeled clear-sky; DA: D-1 cleared",
    }
