"""Checks on the dataset helpers and generated notices, using the synthetic frame (no live pull).

These cover the DST fall-back hour map, the clear-sky solar shape, schema and spread identity,
the look-back window ending the day before the trade date, features taken from D-1 only,
notice severity from the net-load percentile, and the on-disk cache when one is already present.
"""

import pandas as pd

from gridagent import data, notices


def test_date_he_dst_fall_back():
    ts = pd.Series(pd.date_range("2026-11-01 00:00", periods=6, freq="h", tz="US/Central"))
    out = data._to_date_he(ts)
    assert list(out["he"]) == [1, 2, 2, 3, 4, 5]  # repeated 1 AM hour maps to HE2 twice
    assert set(out["date"]) == {"2026-11-01"}


def test_solar_model_shape():
    assert data.modeled_solar_mw("2026-09-21", 3) == 0.0
    assert data.modeled_solar_mw("2026-09-21", 21) == 0.0
    noon = data.modeled_solar_mw("2026-09-21", 14)
    assert noon > data.modeled_solar_mw("2026-09-21", 18) > data.modeled_solar_mw("2026-09-21", 19) > 0


def test_synthetic_schema(synth_ds):
    assert list(synth_ds.columns) == data.COLUMNS
    assert (synth_ds["data_source"] == "synthetic").all()
    assert (synth_ds["spread"] - (synth_ds["rt_price"] - synth_ds["da_price"])).abs().max() < 0.02


def test_window_excludes_trade_date(synth_ds):
    w = data.spread_window(synth_ds, "2026-09-21", [17, 18, 19, 20])
    assert w.end == "2026-09-20" and "2026-09-21" not in w.spreads.index
    assert w.n_days == 90 and list(w.spreads.columns) == [17, 18, 19, 20]


def test_features_use_previous_day_only(synth_ds):
    f = data.day_features(synth_ds, "2026-09-21", [17, 18, 19, 20])
    prev = synth_ds[(synth_ds.date == "2026-09-20") & (synth_ds.he == 17)].iloc[0]
    he17 = next(r for r in f["hourly_forecast"] if r["hour_ending"] == 17)
    assert he17["load_forecast_mw"] == round(prev.load_mw)
    assert he17["prev_day_da_price"] == round(prev.da_price, 2)


def test_generated_notice_levels(synth_ds):
    f = data.day_features(synth_ds, "2026-09-21", [17, 18, 19, 20])
    for pct, word in [(95, "OPERATING CONDITION NOTICE"), (70, "WEATHER WATCH"), (10, "Normal operations")]:
        text = notices.generate_notice({**f, "peak_net_load_percentile_vs_window": pct}, [17, 18, 19, 20])
        assert word in text and "[generated]" in text
        if pct == 95:
            assert "16:00 and 20:00 CDT" in text


def test_cached_real_dataset_if_present():
    from gridagent import config

    path = config.DATA_DIR / data.CACHE_FILE
    if not path.exists():
        return
    ds = pd.read_csv(path, dtype={"date": str})
    assert list(ds.columns) == data.COLUMNS
    day = ds[ds.date == "2026-09-21"]
    assert sorted(day.he) == list(range(1, 25))
