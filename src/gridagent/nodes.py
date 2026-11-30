"""Agent nodes. LLMs read text, form a thesis, plan volumes, and write critiques; every number
and every pass/fail decision is produced by deterministic code (risk tool + router + validators).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import operator
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

import pandas as pd

from . import config, data, notices, prompts
from .llm import LLMOutputError
from .schemas import BidSchedule, Critique, JobSpec, MarketThesis, MarketThesisLLM, Rationale

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    request: str
    notice: str
    notice_source: str
    job: dict
    features: dict
    thesis: dict
    schedule: dict
    prev_schedule: dict
    diagnostic: dict
    mc_diagnostic: dict
    verdict: str
    cycle: int
    risk_checks: int
    critique: dict
    status: str
    outputs: dict
    audit: Annotated[list, operator.add]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _event(step: str, node: str, payload: Any, **extra) -> list[dict]:
    return [{"step": step, "node": node, "at": _now(), "payload": payload, **extra}]


def _j(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=str)


# --------------------------------------------------------------------------------------
# Deterministic validators (code, not LLM)
# --------------------------------------------------------------------------------------
_NUM = re.compile(r"(?<![\w.])-?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s?([kK])?\b")


def numbers_in(text: str) -> list[float]:
    text = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)  # ISO dates are not quantities
    out = []
    for m in _NUM.finditer(text):
        val = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
        if m.group(3):
            val *= 1000
        out.append(val)
    return out


def _collect_numbers(obj: Any, acc: set[float]) -> set[float]:
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)) and math.isfinite(obj):
        acc.add(abs(float(obj)))
    elif isinstance(obj, str):
        acc.update(abs(x) for x in numbers_in(obj))
        acc.update(float(h) for h in re.findall(r"HE(\d{1,2})", obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_numbers(k, acc)
            _collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, acc)
    return acc


def unsupported_numbers(text: str, payload: Any) -> list[float]:
    """Numbers in ``text`` that do not appear (up to display rounding) in ``payload``."""
    allowed = _collect_numbers(payload, set())
    allowed |= {a * 100 for a in list(allowed) if 0 < a < 1}  # 0.95 -> 95 (%)
    bad = []
    for x in numbers_in(text):
        x = abs(x)
        if not any(abs(x - a) < 0.006 or round(a) == x or round(a, 1) == x or round(a, -2) == x and a >= 1000
                   for a in allowed):
            bad.append(x)
    return bad


def validate_job(job: JobSpec, request: str) -> None:
    if job.node != config.NODE:
        raise ValueError(f"node must be {config.NODE} (only supported node); got {job.node}")
    if not any(abs(n - job.var_limit_usd) < 0.5 for n in numbers_in(request)):
        raise ValueError(f"var_limit_usd {job.var_limit_usd} does not appear in the request text")


def validate_initial(schedule: BidSchedule, thesis: MarketThesis) -> None:
    hours = sorted(b.hour for b in schedule.bids)
    if hours != thesis.target_hours:
        raise ValueError(f"need exactly one bid per target hour {thesis.target_hours}, got {hours}")
    tranche = config.TRANCHES_MW[thesis.confidence]
    for b in schedule.bids:
        bias = thesis.directional_bias[f"HE{b.hour}"]
        want = tranche if bias == "VIRTUAL_DEMAND" else 0.0
        if b.volume_mw != want:
            raise ValueError(f"HE{b.hour}: bias {bias} with confidence {thesis.confidence} must be {want:g} MW")
        _check_side(b)


def _check_side(b) -> None:
    if b.volume_mw > config.MAX_VOLUME_MW:
        raise ValueError(f"HE{b.hour}: volume exceeds {config.MAX_VOLUME_MW:g} MW cap")
    if b.volume_mw % config.VOLUME_STEP_MW:
        raise ValueError(f"HE{b.hour}: volume must be a multiple of {config.VOLUME_STEP_MW:g} MW")
    if (b.volume_mw == 0) != (b.side == "NEUTRAL"):
        raise ValueError(f"HE{b.hour}: 0 MW hours must be NEUTRAL and non-zero hours BUY_DA_SELL_RT")


def validate_revision(schedule: BidSchedule, prev: BidSchedule, critique: Critique) -> None:
    pv = prev.volumes()
    if sorted(schedule.volumes()) != sorted(pv):
        raise ValueError(f"revision must keep the same hours {sorted(pv)}")
    for b in schedule.bids:
        _check_side(b)
        old = pv[b.hour]
        if b.hour in critique.hours_to_cut:
            ceiling = math.floor(old * (1 - critique.min_cut_pct / 100) / config.VOLUME_STEP_MW) * config.VOLUME_STEP_MW
            if b.volume_mw > ceiling:
                raise ValueError(
                    f"HE{b.hour} is flagged: cut {old:g} MW by >= {critique.min_cut_pct:g}% -> at most {ceiling:g} MW"
                )
        elif b.volume_mw != old:
            raise ValueError(f"HE{b.hour} is not flagged and must stay at {old:g} MW")


def cut_requirement(diag: dict, schedule: BidSchedule) -> tuple[list[int], float]:
    """Hours that must be cut and the minimum % (from the deterministic diagnostic)."""
    active = [h for h, v in schedule.volumes().items() if v > 0]
    tail = [h for h in diag.get("tail_contribution_hours", []) if h in active]
    req = diag.get("required_cut_pct_if_targeted")
    if tail and req is not None:
        return sorted(tail), float(req)
    uniform = math.ceil((1 - diag["max_uniform_scale"]) * 100)
    return sorted(active), float(max(uniform, 1))


# --------------------------------------------------------------------------------------
# Pipeline (nodes bound to their dependencies)
# --------------------------------------------------------------------------------------
class Pipeline:
    def __init__(self, llm, risk_client, dataset: pd.DataFrame, out_dir: Path,
                 progress: Callable[[str], None] | None = None):
        self.llm = llm
        self.risk = risk_client
        self.ds = dataset
        self.out_dir = Path(out_dir)
        self.progress = progress or (lambda msg: None)
        self._tools: list[dict] | None = None

    # ---- Step 1 ---------------------------------------------------------------------
    def intake_router(self, state: State) -> dict:
        request = state["request"]
        job = self.llm.structured(
            JobSpec, prompts.INTAKE_SYSTEM, f"Request:\n{request}",
            validate=lambda j: validate_job(j, request),
        )
        self.progress(f"[intake] {job.task} {job.node} {job.date} HE{job.target_hours} limit ${job.var_limit_usd:,.0f}")
        return {"job": job.model_dump(), "cycle": 0, "risk_checks": 0,
                "audit": _event("1-intake", "intake_router", job.model_dump())}

    @staticmethod
    def route_task(state: State) -> str:
        return "analysis_only" if state["job"]["task"] == "ANALYSIS_ONLY" else "schedule"

    # ---- Step 2 ---------------------------------------------------------------------
    def market_analyst(self, state: State) -> dict:
        job = state["job"]
        hours = job["target_hours"]
        features = data.day_features(self.ds, job["date"], hours)
        notice = state.get("notice") or notices.generate_notice(features, hours)
        source = state.get("notice_source") or ("generated" if not state.get("notice") else "provided")
        user = (
            f"Job:\n{_j(job)}\n\nOperator notice ({source}):\n{notice}\n\n"
            f"Structured forecasts (MW, $/MWh):\n{_j(features)}\n\n"
            f"Target hours: {hours}. Give one directional_bias entry for each."
        )

        def check(t: MarketThesisLLM) -> None:
            got = sorted(b.hour for b in t.directional_bias)
            if got != hours:
                raise ValueError(f"directional_bias must cover exactly hours {hours}, got {got}")
            if len(t.market_thesis.split()) < 8 or t.market_thesis.strip().upper() in {"VIRTUAL_DEMAND", "NEUTRAL"}:
                raise ValueError("market_thesis must be a full sentence explaining the physical driver, not a label")
            if not t.reasoning_steps:
                raise ValueError("reasoning_steps must contain the step-by-step reasoning")

        t = self.llm.structured(MarketThesisLLM, prompts.ANALYST_SYSTEM, user, validate=check)
        thesis = MarketThesis(
            target_hours=hours, market_thesis=t.market_thesis, confidence=t.confidence,
            directional_bias={f"HE{b.hour}": b.bias for b in sorted(t.directional_bias, key=lambda b: b.hour)},
            reasoning_steps=t.reasoning_steps,
        )
        self.progress(f"[analyst] {thesis.confidence}: {thesis.market_thesis}")
        return {"features": features, "notice": notice, "notice_source": source, "thesis": thesis.model_dump(),
                "audit": _event("2-thesis", "market_analyst", thesis.model_dump(), notice=notice)}

    # ---- Step 3 / 6 -----------------------------------------------------------------
    def strategy_formulator(self, state: State) -> dict:
        thesis = MarketThesis(**state["thesis"])
        if state.get("critique") and state.get("cycle", 0) > 0:
            prev = BidSchedule(**state["schedule"])
            crit = Critique(**state["critique"])
            user = (
                f"Original thesis:\n{_j(thesis.model_dump(exclude={'reasoning_steps'}))}\n\n"
                f"Your previous schedule:\n{_j(prev.model_dump())}\n\nRisk Auditor critique:\n{_j(crit.model_dump())}"
            )
            step, prev_dump = f"6-revision-c{state['cycle']}", prev.model_dump()
            try:
                sched = self.llm.structured(
                    BidSchedule, prompts.REVISION_SYSTEM, user, validate=lambda s: validate_revision(s, prev, crit)
                )
            except LLMOutputError as exc:
                # No compliant revision: resubmit the previous schedule. It will be rejected again and
                # burn a reflection cycle, so repeated failure ends in the fail-safe, never a silent pass.
                self.progress(f"[formulator] revision failed validation ({exc}); resubmitting previous schedule")
                return {"schedule": prev.model_dump(), "prev_schedule": prev_dump,
                        "audit": _event(step, "strategy_formulator", prev.model_dump(), revision_failed=str(exc))}
        else:
            user = f"Thesis:\n{_j(thesis.model_dump(exclude={'reasoning_steps'}))}"
            sched = self.llm.structured(
                BidSchedule, prompts.FORMULATOR_SYSTEM, user, validate=lambda s: validate_initial(s, thesis)
            )
            step, prev_dump = "3-plan", None
        sched.bids.sort(key=lambda b: b.hour)
        self.progress("[formulator] " + ", ".join(f"HE{b.hour}:{b.volume_mw:g}MW" for b in sched.bids))
        return {"schedule": sched.model_dump(), "prev_schedule": prev_dump,
                "audit": _event(step, "strategy_formulator", sched.model_dump())}

    # ---- Step 4 / 7: ReAct tool use -------------------------------------------------
    def _canonical_args(self, state: State) -> dict:
        job, sched = state["job"], BidSchedule(**state["schedule"])
        return {
            "node": job["node"], "trade_date": job["date"],
            "volumes_mw": {f"HE{h}": v for h, v in sorted(sched.volumes().items())},
            "var_limit_usd": job["var_limit_usd"], "confidence": job["var_confidence"],
        }

    def risk_auditor(self, state: State) -> dict:
        if self._tools is None:
            self._tools = self.risk.list_tools()  # discovered over MCP
        canon = self._canonical_args(state)
        user = f"Job:\n{_j(state['job'])}\n\nCandidate schedule:\n{_j(state['schedule'])}"
        ai = self.llm.tool_call(self._tools, prompts.AUDITOR_REACT_SYSTEM, user)
        calls = list(getattr(ai, "tool_calls", []) or [])
        var_calls = [c for c in calls if c.get("name") == "historical_var"]

        corrections = {}
        if var_calls:
            args = var_calls[0].get("args", {})
            for k, v in canon.items():
                got = args.get(k)
                same = (
                    {str(a).upper(): float(b) for a, b in got.items()} == v if k == "volumes_mw" and isinstance(got, dict)
                    else got == v or (isinstance(v, float) and isinstance(got, (int, float)) and abs(got - v) < 1e-9)
                )
                if not same:
                    corrections[k] = {"llm": got, "used": v}
        forced = not var_calls
        diag = self.risk.call("historical_var", canon)  # numbers always come from the tool
        out: dict = {"diagnostic": diag, "risk_checks": state.get("risk_checks", 0) + 1}
        mc = None
        if any(c.get("name") == "monte_carlo_var" for c in calls):
            mc = self.risk.call("monte_carlo_var", {k: canon[k] for k in ("node", "trade_date", "volumes_mw", "confidence")})
            out["mc_diagnostic"] = mc
        self.progress(
            f"[auditor] tool historical_var -> VaR95 ${diag['portfolio_var_95']:,.2f} (limit ${diag['var_limit']:,.0f})"
            + (" [forced call]" if forced else "") + (f" [corrected args: {list(corrections)}]" if corrections else "")
        )
        out["audit"] = _event(
            f"{'4' if out['risk_checks'] == 1 else '7'}-risk-check-{out['risk_checks']}", "risk_auditor", diag,
            react={"llm_thought": ai.content, "llm_tool_calls": calls, "forced_tool_call": forced,
                   "argument_corrections": corrections}, monte_carlo=mc,
        )
        return out

    # ---- Step 5: Conditional router (plain code) ------------------------------------
    def compliance_router(self, state: State) -> dict:
        diag = state["diagnostic"]
        var, limit = diag["portfolio_var_95"], state["job"]["var_limit_usd"]
        cycle = state.get("cycle", 0)
        if var <= limit:
            verdict, breach = "PASS", 0.0
        else:
            verdict, breach, cycle = "REJECT", round(var - limit, 2), cycle + 1
        self.progress(f"[router] {verdict} (VaR ${var:,.2f} vs ${limit:,.0f}; rejections={cycle})")
        payload = {"verdict": verdict, "var_95": var, "var_limit": limit, "breach_usd": breach, "cycle": cycle}
        return {"verdict": verdict, "cycle": cycle, "audit": _event("5-router", "compliance_router", payload)}

    @staticmethod
    def route_verdict(state: State) -> str:
        if state["verdict"] == "PASS":
            return "dispatch"
        return "revise" if state["cycle"] < config.MAX_REFLECTION_CYCLES else "fail_abort"

    # ---- Step 5b: Auditor critique (role prompting) ---------------------------------
    def auditor_critique(self, state: State) -> dict:
        diag, sched = state["diagnostic"], BidSchedule(**state["schedule"])
        hours, req = cut_requirement(diag, sched)
        breach = round(diag["portfolio_var_95"] - diag["var_limit"], 2)
        user = (
            f"Cycle: {state['cycle']} of {config.MAX_REFLECTION_CYCLES}\nCandidate schedule:\n{_j(sched.model_dump())}\n\n"
            f"Risk diagnostic:\n{_j(diag)}\n\nbreach_usd: {breach}\n"
            f"Hours that must be cut: {hours}\nrequired_cut_pct_if_targeted: {req}"
        )

        def check(c: Critique) -> None:
            if not set(hours) <= set(c.hours_to_cut):
                raise ValueError(f"hours_to_cut must include {hours}")
            if not set(c.hours_to_cut) <= {h for h, v in sched.volumes().items() if v > 0}:
                raise ValueError("hours_to_cut may only contain hours with non-zero volume")
            if c.min_cut_pct < req:
                raise ValueError(f"min_cut_pct must be >= {req}")
            if bad := unsupported_numbers(c.critique, {"d": diag, "b": breach, "h": hours, "r": req, "c": state["cycle"], "s": sched.model_dump()}):
                raise ValueError(f"critique quotes numbers not in the diagnostic: {bad}")

        source = "llm"
        try:
            crit = self.llm.structured(Critique, prompts.AUDITOR_CRITIQUE_SYSTEM, user, validate=check)
        except LLMOutputError as exc:
            log.warning("Critique failed validation (%s); using code-generated critique", exc)
            source = "code_after_validation_failure"
            crit = Critique(
                critique=(f"VaR ${diag['portfolio_var_95']:,.2f} exceeds the ${diag['var_limit']:,.2f} limit by "
                          f"${breach:,.2f}. Cut HE{', HE'.join(map(str, hours))} by at least {req:g}%."),
                hours_to_cut=hours, min_cut_pct=req,
            )
        self.progress(f"[auditor] critique: {crit.critique}")
        payload = {"cycle": state["cycle"], "verdict": "REJECT", "breach_usd": breach, "source": source, **crit.model_dump()}
        return {"critique": crit.model_dump(), "audit": _event(f"5-critique-c{state['cycle']}", "risk_auditor", payload)}

    # ---- Step 8: Final dispatcher ---------------------------------------------------
    def _write_bids(self, sched: BidSchedule, diag: dict) -> Path:
        path = self.out_dir / "recommended_bids.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["hour", "side", "volume_mw", "expected_spread_usd_mwh"])
            for b in sched.bids:
                w.writerow([b.hour, b.side, f"{b.volume_mw:g}", f"{diag['expected_spread_usd_mwh'].get(f'HE{b.hour}', 0.0):.2f}"])
        return path

    def _template_rationale(self, summary: dict, sched: BidSchedule) -> str:
        pos = ", ".join(f"{b.volume_mw:g} MW in HE{b.hour}" for b in sched.bids if b.volume_mw > 0) or "no positions"
        return (
            f"{summary['thesis']} The schedule holds {pos} as BUY_DA_SELL_RT virtual demand. "
            f"Portfolio 95% historical VaR is ${summary['var_95']:,.2f} against a ${summary['var_limit']:,.2f} limit, "
            f"cleared after {summary['reflection_cycles_used']} reflection cycle(s). "
            f"Expected P&L is ${summary['expected_pnl']:,.2f}."
        )

    def final_dispatcher(self, state: State) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        job, diag, sched = state["job"], state["diagnostic"], BidSchedule(**state["schedule"])
        summary = {
            "node": job["node"], "date": job["date"], "target_hours": job["target_hours"],
            "var_95": diag["portfolio_var_95"], "var_limit": job["var_limit_usd"], "status": "PASS",
            "risk_checks": state["risk_checks"], "reflection_cycles_used": state["cycle"],
            "expected_pnl": diag["expected_pnl"], "total_mwh": diag["total_mwh"],
            "cvar_95": diag["portfolio_cvar_95"], "mc_var_95": (state.get("mc_diagnostic") or {}).get("mc_var_95"),
            "thesis": state["thesis"]["market_thesis"], "confidence": state["thesis"]["confidence"],
            "window": diag.get("window"), "data_source": diag.get("data_source"), "solar_source": "modeled",
            "model": getattr(self.llm, "model_name", "unknown"), "notice_source": state.get("notice_source"),
        }
        verified = {"summary": summary, "schedule": sched.model_dump(), "diagnostic": diag, "notice": state.get("notice", "")}
        user = f"Verified payload:\n{_j(verified)}"
        source = "llm"

        def check(r: Rationale) -> None:
            if bad := unsupported_numbers(r.rationale, verified):
                raise ValueError(f"rationale quotes figures not in the verified payload: {bad}")

        try:
            r = self.llm.structured(Rationale, prompts.DISPATCHER_SYSTEM, user, validate=check)
            rationale = r.rationale.strip()
        except Exception as exc:  # validation guardrail: never ship unverified figures
            log.warning("Rationale rejected by number check (%s); using template", exc)
            rationale, source = self._template_rationale(summary, sched), "template_after_validation_failure"
        summary["rationale_source"] = source

        files = {
            "recommended_bids": str(self._write_bids(sched, diag)),
            "summary": str(self.out_dir / "summary.json"),
            "rationale": str(self.out_dir / "rationale.txt"),
            "audit_trail": str(self.out_dir / "audit_trail.json"),
        }
        Path(files["summary"]).write_text(_j(summary) + "\n")
        Path(files["rationale"]).write_text(self._report(summary, sched, diag, rationale))
        self.progress(f"[dispatcher] wrote {self.out_dir}")
        audit = state.get("audit", []) + _event("8-dispatch", "final_dispatcher", summary, rationale=rationale)
        Path(files["audit_trail"]).write_text(_j({"request": state["request"], "events": audit}) + "\n")
        return {"status": "PASS", "outputs": {"files": files, "summary": summary, "rationale": rationale},
                "audit": audit[-1:]}

    @staticmethod
    def _report(summary: dict, sched: BidSchedule, diag: dict, rationale: str) -> str:
        lines = [f"[FINAL VIRTUAL BID SCHEDULE - ERCOT {summary['node']} - {summary['date']}]"]
        for b in sched.bids:
            es = diag["expected_spread_usd_mwh"].get(f"HE{b.hour}", 0.0)
            pos = f"+{b.volume_mw:g} MW" if b.volume_mw else "0 MW (Neutral)"
            lines.append(f"HE{b.hour}: {pos}  (Expected Spread: {es:+.2f} $/MWh)")
        lines.append(
            f"Portfolio 95% Historical VaR: ${summary['var_95']:,.2f} vs limit ${summary['var_limit']:,.2f} "
            f"(cleared after {summary['risk_checks']} risk check(s), {summary['reflection_cycles_used']} reflection cycle(s))"
        )
        lines.append(f"Expected P&L: ${summary['expected_pnl']:,.2f}")
        lines += ["", "Rationale:", rationale, ""]
        return "\n".join(lines)

    # ---- Fail-safe ------------------------------------------------------------------
    def fail_safe(self, state: State) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        job, diag = state["job"], state["diagnostic"]
        zero = BidSchedule(bids=[{"hour": h, "side": "NEUTRAL", "volume_mw": 0} for h in job["target_hours"]])
        alert = (
            f"RISK FAILURE ALERT: schedule for {job['node']} {job['date']} did not clear the "
            f"${job['var_limit_usd']:,.2f} VaR limit within {config.MAX_REFLECTION_CYCLES} reflection cycles "
            f"(last VaR95 ${diag['portfolio_var_95']:,.2f}). All positions overridden to 0 MW."
        )
        summary = {
            "node": job["node"], "date": job["date"], "target_hours": job["target_hours"], "var_95": 0.0,
            "last_candidate_var_95": diag["portfolio_var_95"], "var_limit": job["var_limit_usd"],
            "status": "FAIL_SAFE", "risk_checks": state["risk_checks"], "reflection_cycles_used": state["cycle"],
            "expected_pnl": 0.0, "total_mwh": 0.0, "alert": alert,
            "model": getattr(self.llm, "model_name", "unknown"),
        }
        files = {
            "recommended_bids": str(self._write_bids(zero, diag)),
            "summary": str(self.out_dir / "summary.json"),
            "risk_alert": str(self.out_dir / "risk_alert.txt"),
            "audit_trail": str(self.out_dir / "audit_trail.json"),
        }
        Path(files["summary"]).write_text(_j(summary) + "\n")
        Path(files["risk_alert"]).write_text(alert + "\n")
        audit = state.get("audit", []) + _event("fail-safe", "fail_safe", summary)
        Path(files["audit_trail"]).write_text(_j({"request": state["request"], "events": audit}) + "\n")
        self.progress(f"[fail-safe] {alert}")
        return {"status": "FAIL_SAFE", "schedule": zero.model_dump(),
                "outputs": {"files": files, "summary": summary, "rationale": alert}, "audit": audit[-1:]}

    # ---- Analysis-only branch -------------------------------------------------------
    def analysis_report(self, state: State) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        job = state["job"]
        stats = self.risk.call("spread_window_summary", {"node": job["node"], "trade_date": job["date"], "hours": job["target_hours"]})
        report = {"job": job, "thesis": state["thesis"], "notice": state.get("notice"), "spread_window": stats}
        path = self.out_dir / "analysis.json"
        path.write_text(_j(report) + "\n")
        self.progress(f"[analysis] wrote {path}")
        return {"status": "ANALYSIS_ONLY", "outputs": {"files": {"analysis": str(path)}, "summary": report},
                "audit": _event("analysis", "analysis_report", report)}
