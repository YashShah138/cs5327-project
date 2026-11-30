"""Unit tests of the code-side validators that reject bad LLM output before it is used.

These check number grounding (dates and hour labels are not quantities; invented dollars fail),
that the parsed VaR limit appears in the request and the node is HB_NORTH, the initial 50 MW
tranche rules, revisions that may cut only flagged hours, and the uniform-cut fallback when
the risk diagnostic has no targeted cut.
"""

import pytest

from gridagent import nodes
from gridagent.schemas import BidSchedule, Critique, JobSpec, MarketThesis

THESIS = MarketThesis(
    target_hours=[17, 18, 19, 20], market_thesis="x", confidence="HIGH",
    directional_bias={"HE17": "VIRTUAL_DEMAND", "HE18": "VIRTUAL_DEMAND", "HE19": "VIRTUAL_DEMAND", "HE20": "NEUTRAL"},
)


def sched(*vols):
    return BidSchedule(bids=[
        {"hour": h, "side": "BUY_DA_SELL_RT" if v else "NEUTRAL", "volume_mw": v} for h, v in zip([17, 18, 19, 20], vols)
    ])


def test_numbers_in():
    # ISO dates and hour labels like "HE17" are not treated as quantities
    assert nodes.numbers_in("VaR $43,800.50 vs $50k on 2026-09-21, HE17 cut 30%") == [43800.5, 50000, 30]


def test_unsupported_numbers():
    payload = {"var": 43812.34, "limit": 50000.0, "conf": 0.95, "hours": [17, 18]}
    assert nodes.unsupported_numbers("VaR $43,812.34 under $50,000 at 95% in HE17", payload) == []
    assert nodes.unsupported_numbers("VaR $43,800 (rounded)", payload) == []
    assert nodes.unsupported_numbers("profit of $12,345", payload) == [12345]


def test_validate_job_checks_limit_in_text():
    job = JobSpec(task="VIRTUAL_BID_SCHEDULE", node="HB_NORTH", date="2026-09-21",
                  target_hours=[17, 18], var_limit_usd=50000, var_confidence=0.95)
    nodes.validate_job(job, "limit of $50,000")
    with pytest.raises(ValueError):
        nodes.validate_job(job, "limit of $5,000")
    with pytest.raises(ValueError):
        nodes.validate_job(job.model_copy(update={"node": "HB_SOUTH"}), "limit of $50,000")


def test_validate_initial_tranches():
    nodes.validate_initial(sched(50, 50, 50, 0), THESIS)
    with pytest.raises(ValueError, match="must be 50"):
        nodes.validate_initial(sched(25, 50, 50, 0), THESIS)
    with pytest.raises(ValueError, match="must be 0"):
        nodes.validate_initial(sched(50, 50, 50, 50), THESIS)
    bad_side = BidSchedule(bids=[{"hour": 17, "side": "NEUTRAL", "volume_mw": 50}] + sched(50, 50, 50, 0).bids[1:])
    with pytest.raises(ValueError):
        nodes.validate_initial(bad_side, THESIS)


def test_validate_revision_only_flagged_hours():
    prev = sched(50, 50, 50, 0)
    crit = Critique(critique="cut", hours_to_cut=[18, 19], min_cut_pct=30)
    nodes.validate_revision(sched(50, 35, 35, 0), prev, crit)
    with pytest.raises(ValueError, match="at most 35"):
        nodes.validate_revision(sched(50, 40, 35, 0), prev, crit)
    with pytest.raises(ValueError, match="must stay"):
        nodes.validate_revision(sched(45, 35, 35, 0), prev, crit)
    with pytest.raises(ValueError, match="multiple of 5"):
        nodes.validate_revision(sched(50, 32, 35, 0), prev, crit)


def test_cut_requirement_fallback_uniform():
    s = sched(50, 50, 50, 0)
    hours, pct = nodes.cut_requirement({"tail_contribution_hours": [19], "required_cut_pct_if_targeted": 40,
                                        "max_uniform_scale": 0.8}, s)
    assert hours == [19] and pct == 40
    hours, pct = nodes.cut_requirement({"tail_contribution_hours": [19], "required_cut_pct_if_targeted": None,
                                        "max_uniform_scale": 0.8}, s)
    assert hours == [17, 18, 19] and pct == 20
