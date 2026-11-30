"""Streamlit GUI for the agentic virtual-bidding pipeline.

Launch with ``gridagent gui`` (or ``streamlit run src/gridagent/gui.py``). Every number shown here
comes from the pipeline's verified state (MCP risk tool output and code-checked schedules); the GUI
only re-formats it. "Actual" columns use realized prices from the cached dataset and are hindsight
that the agents never see.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from gridagent import config, data, notices
from gridagent.graph import run_pipeline
from gridagent.llm import LLMUnavailable, check_ollama

st.set_page_config(page_title="GridAgent · Virtual Bidding Desk", page_icon="⚡", layout="wide")

STEP_LABELS = {
    "intake": "1 · Intake",
    "analyst": "2 · Market Analyst",
    "formulator": "3 · Strategy Formulator",
    "auditor": "4 · Risk Auditor",
    "router": "5 · Compliance Router",
    "dispatcher": "6 · Dispatcher",
    "fail-safe": "Fail-safe",
    "analysis": "Analysis report",
}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cached ERCOT data…")
def dataset() -> pd.DataFrame:
    return data.load_dataset(allow_fetch=False)


def ollama_status() -> str | None:
    try:
        check_ollama()
        return None
    except LLMUnavailable as exc:
        return str(exc)


def clock(h: int) -> str:
    h %= 24
    return f"{12 if h % 12 == 0 else h % 12} {'AM' if h < 12 else 'PM'}"


def hour_label(he: int) -> str:
    return f"HE{he} ({clock(he - 1)}–{clock(he)})"


def money(x: float | None, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "—"
    s = f"${abs(x):,.2f}"
    if not signed:
        return s
    return f"+{s}" if x > 0 else (f"−{s}" if x < 0 else s)


def action_text(mw: float) -> str:
    if mw <= 0:
        return "No trade"
    return f"BUY {mw:g} MW day-ahead, SELL {mw:g} MW real-time"


def color_signed(v):
    if isinstance(v, (int, float)) and not pd.isna(v):
        if v > 0:
            return "color: #1a7f5a; font-weight: 600"
        if v < 0:
            return "color: #c0392b; font-weight: 600"
    return ""


def events(state: dict) -> list[dict]:
    return state.get("audit", [])


def risk_checks(state: dict) -> list[dict]:
    return [e for e in events(state) if e["node"] == "risk_auditor" and "react" in e]


def first_plan(state: dict) -> dict[int, float]:
    plans = [e for e in events(state) if e["node"] == "strategy_formulator"]
    if not plans:
        return {}
    return {b["hour"]: float(b["volume_mw"]) for b in plans[0]["payload"]["bids"]}


# --------------------------------------------------------------------------------------
# Sidebar: system status + how to read the page
# --------------------------------------------------------------------------------------
ds = dataset()
dates = sorted(ds["date"].unique())
first_day, last_day = dt.date.fromisoformat(dates[0]), dt.date.fromisoformat(dates[-1])
min_trade = first_day + dt.timedelta(days=config.WINDOW_DAYS + 1)
max_trade = last_day + dt.timedelta(days=1)

with st.sidebar:
    st.header("System status")
    err = ollama_status()
    if err:
        st.error("LLM offline")
        st.caption(err)
    else:
        st.success(f"LLM ready · {config.OLLAMA_MODEL} (local Ollama)")
    src = ds["data_source"].iloc[0]
    st.info(f"Data: {src} · {config.NODE}\n\n{dates[0]} → {dates[-1]} ({len(ds):,} hourly rows)")
    st.divider()
    st.subheader("How to read the results")
    st.markdown(
        "- **The trade**: buy power in the day-ahead market and sell it back in real time "
        "(a *virtual demand* bid). No physical power changes hands.\n"
        "- **Δ$ per hour** = MW × (real-time price − day-ahead price). "
        "Positive means profit: real time cleared above day-ahead.\n"
        "- **Expected Δ$** uses the average spread on similar high-net-load days in the last 90 days.\n"
        "- **Actual Δ$** uses prices that cleared that day (hindsight, never shown to the agents).\n"
        "- **VaR 95%**: the loss you should exceed only about 1 day in 20."
    )

# --------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------
st.title("⚡ GridAgent · Virtual Bidding Desk")
st.caption("Agents propose the trades; deterministic code computes every risk number and can veto every bid.")

st.subheader("1. Your request")
mode = st.radio("How do you want to give the request?", ["Build it from a form", "Write it myself"], horizontal=True)

if mode == "Build it from a form":
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1.3])
    default_day = dt.date.fromisoformat(config.SCENARIO_DATE)
    trade_day = c1.date_input("Trade date", value=default_day, min_value=min_trade, max_value=max_trade)
    he_start = c2.selectbox("From hour ending", list(range(1, 25)), index=config.SCENARIO_HOURS[0] - 1, format_func=hour_label)
    he_end = c3.selectbox("To hour ending", list(range(1, 25)), index=config.SCENARIO_HOURS[-1] - 1, format_func=hour_label)
    var_limit = c4.number_input("Max 95% VaR ($)", min_value=100.0, value=float(config.SCENARIO_VAR_LIMIT), step=500.0)
    if he_end < he_start:
        st.error("‘To hour’ must be at or after ‘From hour’.")
        st.stop()
    hours = list(range(he_start, he_end + 1))
    if trade_day == default_day and hours == config.SCENARIO_HOURS and var_limit == config.SCENARIO_VAR_LIMIT:
        request = notices.CASE_STUDY_REQUEST
    else:
        request = notices.request_for(trade_day.isoformat(), hours, var_limit)
    st.text_area("Request sent to the agents", request, height=90, disabled=True)
else:
    request = st.text_area(
        "Request (include the date, the hours ending, and the VaR limit in dollars)",
        notices.CASE_STUDY_REQUEST, height=110,
    )

st.subheader("2. Market context (operator notice)")
notice_mode = st.radio(
    "Notice", ["Case-study notice (heat + 1,200 MW outage)", "Write my own", "Generate from that day's data"],
    horizontal=True,
)
if notice_mode.startswith("Case-study"):
    notice = notices.CASE_STUDY_NOTICE
    st.text_area("Notice", notice, height=80, disabled=True)
elif notice_mode == "Write my own":
    notice = st.text_area("Notice", "", height=80, placeholder="e.g. Normal operations expected; mild temperatures.")
else:
    notice = None
    st.caption("A notice will be generated from that day's look-ahead-free features (D−1 load, modeled solar).")

run = st.button("▶ Run the agents", type="primary", disabled=bool(err))

# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------
if run:
    out_dir = config.OUTPUT_DIR / "gui" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_lines: list[str] = []
    with st.status("Agents working…", expanded=True) as status:
        def progress(msg: str) -> None:
            tag = msg[1:msg.index("]")] if msg.startswith("[") and "]" in msg else ""
            body = msg[msg.index("]") + 1:].strip() if tag else msg
            log_lines.append(msg)
            status.write(f"**{STEP_LABELS.get(tag, tag)}** — {body}")

        try:
            state = run_pipeline(request=request, notice=notice or None, out_dir=out_dir, progress=progress)
        except Exception as exc:  # surface validation / LLM errors to the user
            status.update(label="Run failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
        status.update(label=f"Done · {state.get('status')}", state="complete", expanded=False)
    st.session_state["result"] = {"state": state, "out_dir": str(out_dir), "log": log_lines, "request": request}

res = st.session_state.get("result")
if not res:
    st.stop()

state, out_dir = res["state"], Path(res["out_dir"])
job = state["job"]
hours = job["target_hours"]
status_ = state.get("status")

st.divider()
st.header("Result")

# ---- Analysis-only branch -------------------------------------------------------------
if status_ == "ANALYSIS_ONLY":
    th = state["thesis"]
    st.info("You asked for analysis only, so no bids were produced.")
    st.markdown(f"**Thesis ({th['confidence']} confidence):** {th['market_thesis']}")
    st.dataframe(pd.DataFrame([{"Hour": hour_label(int(k[2:])), "Direction": v} for k, v in th["directional_bias"].items()]),
                 hide_index=True, width="stretch")
    st.stop()

diag = state["diagnostic"]
summary = state["outputs"]["summary"]
final = {b["hour"]: float(b["volume_mw"]) for b in state["schedule"]["bids"]}
plan0 = first_plan(state)
exp_spread = {h: diag["expected_spread_usd_mwh"].get(f"HE{h}", 0.0) for h in hours}
actual = data.realized_spreads(ds, job["date"], hours)
have_actual = len(actual) == len(hours)

# ---- Verdict banner -------------------------------------------------------------------
if status_ == "PASS":
    n = sum(1 for v in final.values() if v > 0)
    cycles = summary["reflection_cycles_used"]
    extra = f" after {cycles} revision{'s' if cycles != 1 else ''}" if cycles else " on the first check"
    st.success(
        f"✅ **APPROVED{extra}.** {n} of {len(hours)} hours get a virtual bid on {job['node']} for {job['date']}. "
        f"Worst-case risk (VaR 95%) is {money(diag['portfolio_var_95'], False)}, within your "
        f"{money(job['var_limit_usd'], False)} limit."
    )
elif status_ == "FAIL_SAFE":
    st.error(
        f"⛔ **FAIL-SAFE: NO TRADES.** No schedule got under the {money(job['var_limit_usd'], False)} limit within "
        f"{config.MAX_REFLECTION_CYCLES} revisions (last attempt: {money(summary['last_candidate_var_95'], False)}). "
        "Every position was set to 0 MW."
    )

# ---- Headline metrics -----------------------------------------------------------------
exp_total = sum(final.get(h, 0) * exp_spread[h] for h in hours)
act_total = sum(final.get(h, 0) * actual[h] for h in hours) if have_actual else None
m = st.columns(5)
m[0].metric("Total volume", f"{sum(final.values()):g} MWh")
m[1].metric("Expected Δ$", money(exp_total), help="Σ MW × average spread on similar high-net-load days")
m[2].metric("Actual Δ$ (hindsight)", money(act_total) if have_actual else "not yet known",
            help="Σ MW × realized (RT − DA) spread for that day, from the cached ERCOT data")
var_used = diag["portfolio_var_95"] if status_ == "PASS" else 0.0
m[3].metric("VaR 95% vs limit", f"{money(var_used, False)} / {money(job['var_limit_usd'], False)}")
m[4].metric("Risk checks · revisions", f"{state.get('risk_checks', 0)} · {state.get('cycle', 0)}")
st.progress(min(1.0, var_used / job["var_limit_usd"]) if job["var_limit_usd"] else 0.0,
            text=f"Risk budget used: {var_used / job['var_limit_usd']:.0%}" if job["var_limit_usd"] else None)

# ---- Action table ---------------------------------------------------------------------
st.subheader("Actions to take")
rows = []
for h in hours:
    mw = final.get(h, 0.0)
    row = {
        "Hour": hour_label(h),
        "Action": action_text(mw),
        "MW": mw,
        "Expected spread ($/MWh)": exp_spread[h],
        "Expected Δ$": mw * exp_spread[h],
    }
    if have_actual:
        row["Actual spread ($/MWh)"] = round(actual[h], 2)
        row["Actual Δ$"] = round(mw * actual[h], 2)
    rows.append(row)
total = {"Hour": "TOTAL", "Action": "", "MW": sum(final.values()), "Expected spread ($/MWh)": None, "Expected Δ$": exp_total}
if have_actual:
    total.update({"Actual spread ($/MWh)": None, "Actual Δ$": act_total})
table = pd.DataFrame(rows + [total])
money_cols = [c for c in table.columns if "Δ$" in c]
spread_cols = [c for c in table.columns if "spread" in c]
st.dataframe(
    table.style.map(color_signed, subset=money_cols + spread_cols)
    .format({**{c: lambda v: money(v) for c in money_cols}, **{c: "{:+.2f}" for c in spread_cols}, "MW": "{:g}"}, na_rep=""),
    hide_index=True, width="stretch",
)
st.caption("Δ$ = MW × (real-time price − day-ahead price). Green is profit, red is loss. "
           + ("Actual columns are hindsight: the agents never saw these prices." if have_actual
              else "No realized prices exist in the dataset for this date yet."))

r1, r2 = st.columns(2)
r1.markdown(
    f"**Risk in plain English.** On a bad day (1 in 20), this schedule could lose about "
    f"**{money(var_used, False)}**. The average of the worst 5% of days is "
    f"**{money(diag['portfolio_cvar_95'] if status_ == 'PASS' else 0.0, False)}**. "
    f"Measured by replaying {diag['scenario_days']} real days ({diag['window']['start']} → {diag['window']['end']})."
)
th = state["thesis"]
r2.markdown(f"**Why ({th['confidence']} confidence).** {th['market_thesis']}")

# ---- What the risk check changed -------------------------------------------------------
var_path = [e["payload"]["portfolio_var_95"] for e in risk_checks(state)]
if plan0 and (plan0 != final or len(var_path) > 1):
    st.subheader("What the risk check changed")
    chg_rows = []
    for h in hours:
        d_mw = final.get(h, 0.0) - plan0.get(h, 0.0)
        row = {"Hour": hour_label(h), "First plan (MW)": plan0.get(h, 0.0), "Final (MW)": final.get(h, 0.0),
               "Change (MW)": d_mw, "Expected Δ$ change": d_mw * exp_spread[h] + 0.0}
        if have_actual:
            row["Actual Δ$ change"] = round(d_mw * actual[h], 2) + 0.0
        chg_rows.append(row)
    chg = pd.DataFrame(chg_rows)
    d_cols = [c for c in chg.columns if "Δ$" in c]
    st.dataframe(
        chg.style.map(color_signed, subset=["Change (MW)"] + d_cols)
        .format({"First plan (MW)": "{:g}", "Final (MW)": "{:g}", "Change (MW)": "{:+g}",
                 **{c: lambda v: money(v) for c in d_cols}}),
        hide_index=True, width="stretch",
    )
    if have_actual:
        saved = chg["Actual Δ$ change"].sum()
        st.caption(f"With hindsight, the revision changed the day's actual result by {money(saved)} "
                   "compared with the first plan.")
    path = " → ".join(money(v, False) for v in var_path)
    st.markdown(f"**VaR at each check:** {path} &nbsp; (limit {money(job['var_limit_usd'], False)})")
    for e in events(state):
        if e["step"].startswith("5-critique"):
            p = e["payload"]
            st.warning(f"**Critique (revision {p['cycle']}):** {p['critique']}  \n"
                       f"Hours to cut: {', '.join(f'HE{h}' for h in p['hours_to_cut'])} · minimum cut {p['min_cut_pct']:g}%")

# ---- Step-by-step trace ---------------------------------------------------------------
st.subheader("How the agents got here")
for e in events(state):
    node, p = e["node"], e["payload"]
    if node == "intake_router":
        with st.expander("1 · Intake: turned your request into a job spec"):
            st.json(p)
    elif node == "market_analyst":
        with st.expander(f"2 · Market Analyst: {p['confidence']} confidence"):
            st.markdown(f"**Notice used:** {e.get('notice', '')}")
            st.markdown(f"**Thesis:** {p['market_thesis']}")
            st.markdown("**Reasoning steps:**\n" + "\n".join(f"1. {s}" for s in p["reasoning_steps"]))
            st.dataframe(pd.DataFrame([{"Hour": hour_label(int(k[2:])), "Direction": v} for k, v in p["directional_bias"].items()]),
                         hide_index=True)
            st.markdown("**Inputs it saw (computed by code, D−1 data only):**")
            st.json(state.get("features", {}), expanded=False)
    elif node == "strategy_formulator":
        title = "3 · Strategy Formulator: " + ("revised schedule" if "revision" in e["step"] else "first plan")
        with st.expander(title):
            st.markdown(", ".join(f"HE{b['hour']}: **{b['volume_mw']:g} MW**" for b in p["bids"]))
            if p.get("planning_notes"):
                st.caption(p["planning_notes"])
    elif node == "risk_auditor" and "react" in e:
        r = e["react"]
        with st.expander(f"4 · Risk Auditor: MCP tool call → VaR {money(p['portfolio_var_95'], False)}"):
            calls = r.get("llm_tool_calls") or []
            st.markdown("**Tool call made by the LLM:**" if calls else "**The LLM made no tool call, so code forced one.**")
            if calls:
                st.code(json.dumps({"tool": calls[0].get("name"), "args": calls[0].get("args")}, indent=1), language="json")
            if r.get("argument_corrections"):
                st.markdown("**Arguments corrected by code:**")
                st.json(r["argument_corrections"], expanded=False)
            c = st.columns(3)
            c[0].metric("VaR 95%", money(p["portfolio_var_95"], False))
            c[1].metric("CVaR 95%", money(p["portfolio_cvar_95"], False))
            c[2].metric("Hours driving the tail", ", ".join(f"HE{h}" for h in p["tail_contribution_hours"]) or "none")
            st.json(p, expanded=False)
    elif node == "compliance_router":
        icon = "✅" if p["verdict"] == "PASS" else "❌"
        with st.expander(f"5 · Compliance Router (plain code): {icon} {p['verdict']}"):
            st.markdown(f"VaR {money(p['var_95'], False)} vs limit {money(p['var_limit'], False)}"
                        + (f" · over by {money(p['breach_usd'], False)}" if p["breach_usd"] else ""))
    elif e["step"].startswith("5-critique"):
        with st.expander(f"5b · Auditor Critique (revision {p['cycle']})"):
            st.markdown(p["critique"])
            st.caption(f"source: {p['source']}")
    elif node == "final_dispatcher":
        with st.expander("6 · Dispatcher: wrote the bids and rationale"):
            st.markdown(e.get("rationale", ""))
            st.caption(f"rationale source: {p.get('rationale_source')}")
    elif node == "fail_safe":
        with st.expander("Fail-safe: all positions set to 0 MW"):
            st.markdown(p.get("alert", ""))

# ---- Files ----------------------------------------------------------------------------
st.subheader("Files")
st.caption(f"Saved in `{out_dir}`")
cols = st.columns(4)
for i, name in enumerate(["recommended_bids.csv", "rationale.txt", "summary.json", "audit_trail.json"]):
    f = out_dir / name
    if f.exists():
        cols[i].download_button(name, f.read_bytes(), file_name=name, width="stretch")
