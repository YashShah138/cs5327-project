"""Exercise the real MCP stdio transport against the server on a synthetic dataset.

These check that the three risk tools are advertised, that historical VaR over stdio matches
the in-process library on the same window, and that a node other than HB_NORTH is rejected.
"""

import pytest

from gridagent import data, risk
from gridagent.risk_client import RiskToolClient, RiskToolError


@pytest.fixture
def synth_dir(tmp_path, monkeypatch, synth_ds):
    synth_ds.to_csv(tmp_path / data.CACHE_FILE, index=False)
    monkeypatch.setenv("GRIDAGENT_DATA_DIR", str(tmp_path))
    return tmp_path


def test_mcp_tools_discovered(synth_dir):
    names = {t["function"]["name"] for t in RiskToolClient().list_tools()}
    assert names == {"historical_var", "monte_carlo_var", "spread_window_summary"}


def test_mcp_var_matches_library(synth_dir, synth_ds):
    vols = {"HE17": 50, "HE18": 35, "HE19": 35, "HE20": 0}
    out = RiskToolClient().call("historical_var", {"node": "HB_NORTH", "trade_date": "2026-09-21",
                                                   "volumes_mw": vols, "var_limit_usd": 50000})
    w = data.spread_window(synth_ds, "2026-09-21", [17, 18, 19, 20])
    direct = risk.historical_var(w.spreads, {17: 50, 18: 35, 19: 35, 20: 0}, 50000, net_load=w.net_load)
    assert out["portfolio_var_95"] == direct["portfolio_var_95"]
    assert out["data_source"] == "synthetic"


def test_mcp_rejects_other_nodes(synth_dir):
    with pytest.raises(RiskToolError):
        RiskToolClient().call("historical_var", {"node": "HB_SOUTH", "trade_date": "2026-09-21",
                                                 "volumes_mw": {"HE17": 1}, "var_limit_usd": 1})
