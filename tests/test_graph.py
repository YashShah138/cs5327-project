"""End-to-end routing tests of the LangGraph with a scripted LLM (no Ollama needed).

These check the deterministic control flow: PASS -> dispatch, REJECT -> critique -> revision,
cycle cap -> fail-safe with every position at 0 MW, and the analysis-only branch.
"""

import csv
import json
import re

from gridagent import config, nodes
from gridagent.graph import run_pipeline
from gridagent.schemas import Critique

from .conftest import ScriptedLLM

HOURS = [17, 18, 19, 20]
THESIS = {
    "reasoning_steps": ["outage", "solar decline"], "market_thesis": "A same-day 1.2 GW outage during the evening solar decline tightens real-time supply.",
    "confidence": "HIGH",
    "directional_bias": [{"hour": 17, "bias": "VIRTUAL_DEMAND"}, {"hour": 18, "bias": "VIRTUAL_DEMAND"},
                         {"hour": 19, "bias": "VIRTUAL_DEMAND"}, {"hour": 20, "bias": "NEUTRAL"}],
}
PLAN = {"bids": [{"hour": 17, "side": "BUY_DA_SELL_RT", "volume_mw": 50}, {"hour": 18, "side": "BUY_DA_SELL_RT", "volume_mw": 50},
                 {"hour": 19, "side": "BUY_DA_SELL_RT", "volume_mw": 50}, {"hour": 20, "side": "NEUTRAL", "volume_mw": 0}]}


def job(limit, task="VIRTUAL_BID_SCHEDULE"):
    return {"task": task, "node": "HB_NORTH", "date": "2026-09-21", "target_hours": HOURS,
            "var_limit_usd": limit, "var_confidence": 0.95}


def request(limit):
    return f"Schedule HE17 to 20 on 2026-09-21 with max 95% VaR of ${limit:,.0f}."


def critique_from_prompt(user: str) -> Critique:
    hours = json.loads(re.search(r"Hours that must be cut: (\[.*?\])", user).group(1))
    pct = float(re.search(r"required_cut_pct_if_targeted: ([\d.]+)", user).group(1))
    return Critique(critique="Cut the tail hours.", hours_to_cut=hours, min_cut_pct=pct)


def revise_from_prompt(user: str):
    from gridagent.schemas import BidSchedule

    prev = json.loads(user.split("Your previous schedule:\n")[1].split("\n\nRisk Auditor critique:")[0])
    crit = json.loads(user.split("Risk Auditor critique:\n")[1])
    for b in prev["bids"]:
        if b["hour"] in crit["hours_to_cut"]:
            v = int(b["volume_mw"] * (1 - crit["min_cut_pct"] / 100) // 5 * 5)
            b.update(volume_mw=v, side="BUY_DA_SELL_RT" if v else "NEUTRAL")
    return BidSchedule(**prev)


def rationale(user):
    from gridagent.schemas import Rationale

    return Rationale(rationale="The schedule stays within the VaR limit.")


def test_pass_path(tmp_path, synth_ds, risk_client):
    llm = ScriptedLLM({"JobSpec": [job(1e7)], "MarketThesisLLM": [THESIS], "BidSchedule": [PLAN], "Rationale": [rationale]},
                      tool_args={"node": "HB_NORTH"})
    s = run_pipeline(request(1e7), notice="TEST NOTICE", out_dir=tmp_path, progress=None,
                     llm=llm, risk_client=risk_client, dataset=synth_ds)
    assert s["status"] == "PASS" and s["risk_checks"] == 1 and s["cycle"] == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "PASS" and summary["reflection_cycles_used"] == 0
    rows = list(csv.DictReader((tmp_path / "recommended_bids.csv").open()))
    assert [r["volume_mw"] for r in rows] == ["50", "50", "50", "0"]
    react = next(e for e in json.loads((tmp_path / "audit_trail.json").read_text())["events"] if e["node"] == "risk_auditor")
    assert react["react"]["argument_corrections"]  # LLM's partial args were corrected by code


def test_reflection_loop_then_pass(tmp_path, synth_ds, risk_client):
    plan_var = risk_client.call("historical_var", {"node": "HB_NORTH", "trade_date": "2026-09-21", "var_limit_usd": 1,
                                                   "volumes_mw": {"HE17": 50, "HE18": 50, "HE19": 50, "HE20": 0}})
    limit = round(plan_var["portfolio_var_95"] * 0.7)
    llm = ScriptedLLM({"JobSpec": [job(limit)], "MarketThesisLLM": [THESIS], "BidSchedule": [PLAN, revise_from_prompt],
                       "Critique": [critique_from_prompt], "Rationale": [rationale]})
    s = run_pipeline(request(limit), notice="TEST NOTICE", out_dir=tmp_path, progress=None,
                     llm=llm, risk_client=risk_client, dataset=synth_ds)
    assert s["status"] == "PASS"
    assert s["risk_checks"] == 2 and s["cycle"] == 1
    assert s["outputs"]["summary"]["var_95"] <= limit
    react = [e for e in s["audit"] if e["node"] == "risk_auditor" and "react" in e]
    assert all(e["react"]["forced_tool_call"] for e in react)  # scripted LLM made no tool call -> forced


def test_fail_safe_after_cycle_cap(tmp_path, synth_ds, risk_client, monkeypatch):
    monkeypatch.setattr(config, "MAX_REFLECTION_CYCLES", 2)
    bad_revision = {**PLAN}  # violates the critique -> rejected by validator every time
    llm = ScriptedLLM({"JobSpec": [job(1)], "MarketThesisLLM": [THESIS], "BidSchedule": [PLAN] + [bad_revision] * 3,
                       "Critique": [critique_from_prompt] * 3})
    s = run_pipeline(request(1), notice="TEST NOTICE", out_dir=tmp_path, progress=None,
                     llm=llm, risk_client=risk_client, dataset=synth_ds)
    assert s["status"] == "FAIL_SAFE" and s["cycle"] == 2
    assert all(b["volume_mw"] == 0 for b in s["schedule"]["bids"])
    assert (tmp_path / "risk_alert.txt").exists()
    rows = list(csv.DictReader((tmp_path / "recommended_bids.csv").open()))
    assert all(r["volume_mw"] == "0" and r["side"] == "NEUTRAL" for r in rows)


def test_cycle_cap_constant_is_three():
    assert config.MAX_REFLECTION_CYCLES == 3
    assert nodes.Pipeline.route_verdict({"verdict": "REJECT", "cycle": 2}) == "revise"
    assert nodes.Pipeline.route_verdict({"verdict": "REJECT", "cycle": 3}) == "fail_abort"
    assert nodes.Pipeline.route_verdict({"verdict": "PASS", "cycle": 3}) == "dispatch"


def test_analysis_only_branch(tmp_path, synth_ds, risk_client):
    llm = ScriptedLLM({"JobSpec": [job(50000, task="ANALYSIS_ONLY")], "MarketThesisLLM": [THESIS]})
    s = run_pipeline(request(50000), notice=None, out_dir=tmp_path, progress=None,
                     llm=llm, risk_client=risk_client, dataset=synth_ds)
    assert s["status"] == "ANALYSIS_ONLY" and (tmp_path / "analysis.json").exists()
    assert "BidSchedule" not in llm.seen
    assert s["notice_source"] == "generated"
