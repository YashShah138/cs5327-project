"""LangGraph cyclic graph wiring the agents, the MCP risk tool, and the code-only router."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from langgraph.graph import END, START, StateGraph

from . import config, data, notices
from .llm import LLM, check_ollama
from .nodes import Pipeline, State
from .risk_client import RiskToolClient


def build_graph(pipe: Pipeline):
    g = StateGraph(State)
    g.add_node("intake_router", pipe.intake_router)
    g.add_node("market_analyst", pipe.market_analyst)
    g.add_node("strategy_formulator", pipe.strategy_formulator)
    g.add_node("risk_auditor", pipe.risk_auditor)
    g.add_node("compliance_router", pipe.compliance_router)
    g.add_node("auditor_critique", pipe.auditor_critique)
    g.add_node("final_dispatcher", pipe.final_dispatcher)
    g.add_node("fail_safe", pipe.fail_safe)
    g.add_node("analysis_report", pipe.analysis_report)

    g.add_edge(START, "intake_router")
    g.add_edge("intake_router", "market_analyst")
    g.add_conditional_edges("market_analyst", pipe.route_task,
                            {"schedule": "strategy_formulator", "analysis_only": "analysis_report"})
    g.add_edge("strategy_formulator", "risk_auditor")
    g.add_edge("risk_auditor", "compliance_router")
    g.add_conditional_edges("compliance_router", pipe.route_verdict,
                            {"dispatch": "final_dispatcher", "revise": "auditor_critique", "fail_abort": "fail_safe"})
    g.add_edge("auditor_critique", "strategy_formulator")
    g.add_edge("final_dispatcher", END)
    g.add_edge("fail_safe", END)
    g.add_edge("analysis_report", END)
    return g.compile()


def run_pipeline(
    request: str = notices.CASE_STUDY_REQUEST,
    notice: str | None = notices.CASE_STUDY_NOTICE,
    out_dir: Path | None = None,
    progress: Callable[[str], None] | None = print,
    llm=None,
    risk_client=None,
    dataset=None,
    notice_source: str | None = None,
) -> dict:
    """Run the full agentic pipeline once and return the final state."""
    if llm is None:
        check_ollama()
        llm = LLM()
    pipe = Pipeline(
        llm=llm,
        risk_client=risk_client or RiskToolClient(),
        dataset=dataset if dataset is not None else data.load_dataset(),
        out_dir=out_dir or config.OUTPUT_DIR / "run",
        progress=progress,
    )
    graph = build_graph(pipe)
    init: State = {"request": request, "audit": []}
    if notice:
        init["notice"] = notice
        init["notice_source"] = notice_source or "provided"
    # recursion_limit bounds total node visits; the router's cycle cap is the real stop.
    return graph.invoke(init, config={"recursion_limit": 50})
