# Hybrid Agentic Grid Trading & Risk Governance

**AI reasoning meets deterministic VaR risk guardrails** — CS 5327 (Agentic AI) project by Yash Shah & Ameen Zia.

An offline, simulated decision-support pipeline for ERCOT virtual bidding at **HB_NORTH**. LLM agents read an
operator notice and grid forecasts, form a directional thesis, and plan hourly `BUY_DA_SELL_RT` virtual positions;
a deterministic **MCP risk server** computes 95% historical VaR; a code-only router enforces the user's VaR limit
through a bounded **reflection loop**; and a dispatcher writes an auditable schedule. Nothing is ever submitted
to ERCOT. Design documents are in [`docs/`](docs/) — the revised case study
(`docs/Agentic_AI_Case_Study_Revised.docx`) is the spec this code follows.

> **Design rule:** LLMs read text, form a thesis, plan volumes, and write critiques. Every number (VaR, expected
> spread, P&L) and every pass/fail decision is produced by deterministic Python. No LLM computes or judges a number.

## Architecture

```mermaid
graph TD
    START([start]) --> intake_router
    intake_router --> market_analyst
    market_analyst -. schedule .-> strategy_formulator
    market_analyst -. analysis_only .-> analysis_report
    strategy_formulator --> risk_auditor
    risk_auditor <-. MCP stdio .-> mcp[(quant-risk MCP server<br/>historical_var · monte_carlo_var<br/>spread_window_summary)]
    risk_auditor --> compliance_router
    compliance_router -. PASS .-> final_dispatcher
    compliance_router -. "REJECT, cycle < 3" .-> auditor_critique
    compliance_router -. "REJECT, cycle = 3" .-> fail_safe
    auditor_critique -- revise --> strategy_formulator
    final_dispatcher --> END([end])
    fail_safe --> END
    analysis_report --> END
```

| Step | Node | Kind | Class concept | Technique |
|---|---|---|---|---|
| 1 | `intake_router` | LLM | Routing | Structured-output (JSON-schema) prompting; limit cross-checked against request text in code |
| 2 | `market_analyst` | LLM | Multi-agent collaboration, information extraction | Chain-of-thought (steps saved in the audit trail) |
| 3 | `strategy_formulator` | LLM | Planning | Few-shot in-context learning (HIGH=50 / MEDIUM=25 / LOW=0 MW tranches) |
| 4 / 7 | `risk_auditor` | LLM + MCP tool | Tool use | ReAct: native Ollama tool calling against tools discovered over MCP |
| 5 | `compliance_router` | **code** | Conditional routing | VaR ≤ limit → PASS; else REJECT and increment cycle; 3rd rejection → fail-safe |
| 5b | `auditor_critique` | LLM | Reflection | Role prompting (skeptical risk officer) |
| 6 | `strategy_formulator` (revision) | LLM | Iterative self-correction | Critique-conditioned revision prompting |
| 8 | `final_dispatcher` | code + LLM | Multi-agent collaboration | Files written by code; LLM rationale may quote only verified numbers |
| — | `fail_safe` | **code** | Safety stop | Overrides every position to 0 MW and emits a risk-failure alert |

### Guardrails (all deterministic)

* **Schema validation** (pydantic) on every LLM output; invalid output is fed back to the model and retried, then fails loudly.
* **Intake:** the extracted VaR limit must literally appear in the request; only HB_NORTH is accepted.
* **Formulator:** initial volumes must equal the tranche for the thesis confidence; revisions may only cut flagged hours,
  by at least the critique's minimum, on a 5 MW grid, and may never increase a position. If no compliant revision is
  produced, the previous schedule is resubmitted — it is rejected again and burns a cycle, so persistent failure ends in
  the fail-safe, never a silent pass.
* **Risk Auditor (ReAct):** tool arguments the LLM proposes are compared against the actual schedule and job; any
  mismatch is corrected and logged (`argument_corrections`), and if the model skips the tool the call is forced
  (`forced_tool_call`). The numbers always come from the MCP tool.
* **Critique:** must target the tail-driving hours and a minimum cut computed by the risk tool
  (`required_cut_pct_if_targeted`), and may quote only numbers from the diagnostic.
* **Dispatcher:** every figure in the rationale is checked against the verified payload; if the LLM keeps inventing
  numbers, a code template is used and `rationale_source` records it.
* **Loop bound:** at most 3 rejected risk checks, then all positions → 0 MW.

### Risk model

For a schedule *x* (MW per hour) and each day *d* of the 90 calendar days strictly before the trade date:
P&L_d = Σ_h x_h · (RT_{h,d} − DA_{h,d}). **VaR95 = −Percentile₅(P&L_d)**. Replaying whole days keeps cross-hour
dependence and fat tails with no covariance matrix or normality assumption. The tool also returns CVaR95, expected
spread per hour (mean ΔP on the window's top-tercile net-load days), expected P&L, per-hour tail contributions,
`max_uniform_scale` (exact, since VaR is positively homogeneous), and the minimum targeted cut that clears the limit.
`monte_carlo_var` (bootstrap of historical days + Pareto-tailed jumps, clipped to ERCOT's ±$5,000/MWh cap) is an
informational stress view; the limit test uses historical VaR, as specified.

## Data

| Input | Source | Notes |
|---|---|---|
| DA & RT settlement point prices, HB_NORTH | ERCOT historical annual SPP files via `gridstatus` (`get_dam_spp`, `get_rtm_spp`) | RT 15-min SPPs averaged to hourly; DST-safe hour-ending mapping |
| System & North load | ERCOT post-settlement hourly load via `gridstatus` | The agents see a **persistence forecast** (D−1 actuals) so nothing leaks from day D |
| Solar | **Modeled** clear-sky profile (`data.modeled_solar_mw`) | Historical ERCOT solar needs ERCOT API credentials; labelled `solar_source: modeled` |
| DA curve shown to the analyst | D−1 cleared DAM prices | The D curve is not known when virtual bids are due |
| Operator notice | Scenario: the case study's synthetic notice. Backtest: **generated** from each day's own features (`notices.generate_notice`), labelled `[generated]` | Real historical ERCOT notices are not available via `gridstatus` |

`data/hb_north_hourly.csv` is the cached real dataset (Jan 1 – Nov 28, 2026), committed so runs are reproducible
offline. `gridagent fetch-data --refresh` re-downloads it. If a fetch fails and there is no cache, a synthetic dataset
with the same schema is generated and labelled `data_source: synthetic` everywhere it is used.

## Setup

```bash
# 1. Open-source LLM via Ollama (required)
brew install ollama && brew services start ollama
ollama pull qwen2.5:7b            # override with GRIDAGENT_MODEL=<model>

# 2. Python env (3.11+)
uv venv --python 3.12 .venv && uv pip install --python .venv -e ".[dev]"
# or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Usage

```bash
.venv/bin/gridagent run                         # case-study scenario: 2026-09-21, HE17-20, $50,000 VaR limit
.venv/bin/gridagent run --var-limit 4000        # same scenario, tight limit -> exercises the reflection loop
.venv/bin/gridagent run --request "..." --notice-file my_notice.txt --out outputs/custom
.venv/bin/gridagent run --request "..." --generated-notice
.venv/bin/gridagent backtest                    # 14-day holdout, 2026-09-08 .. 2026-09-21
.venv/bin/gridagent stress                      # black swan / static window / Monte Carlo edge cases
.venv/bin/gridagent graph                       # print the LangGraph as Mermaid
.venv/bin/gridagent serve-risk                  # run the MCP risk server on stdio (for any MCP client)
.venv/bin/pytest                                # 30 tests; the live-Ollama test is skipped if Ollama is down
```

Each run writes to its output directory:

* `recommended_bids.csv` — `hour, side, volume_mw, expected_spread_usd_mwh`
* `summary.json` — VaR, limit, status, risk checks, reflection cycles, expected P&L, provenance
* `rationale.txt` — the final schedule report and plain-text rationale
* `audit_trail.json` — every handoff payload, the analyst's chain of thought, ReAct tool calls, critiques
* `risk_alert.txt` — only when the fail-safe fires

### Web GUI

```bash
uv pip install --python .venv -e ".[gui]"       # adds Streamlit
.venv/bin/gridagent gui                         # opens http://localhost:8501
```

Build a request from a form (date, hours ending, VaR limit) or type one yourself, pick a notice, then click
**Run the agents**. Each step streams live as it runs. The results page then shows:

* a verdict banner: approved, or fail-safe with every bid at 0 MW
* the trades for each hour in plain English, e.g. "BUY 50 MW day-ahead, SELL 50 MW real-time"
* **Δ$ per hour** = MW × (real-time − day-ahead price), both expected and, when the date's prices are in
  the dataset, actual. Actual values are hindsight that the agents never see.
* how each reflection cycle changed the MW and the $, and the VaR at each check
* a step-by-step trace showing the analyst's reasoning, the MCP tool calls, the router verdicts and the critiques
* download buttons for the output files

GUI runs are saved to `outputs/gui/<timestamp>/`, which git ignores.

## Results (real ERCOT data, `qwen2.5:7b`)

The case study's figures (VaR $62,450 → $43,800, etc.) were illustrative. Everything below is computed from real
2026 HB_NORTH prices; outputs are committed under [`outputs/`](outputs/).

### Case-study scenario — 2026-09-21, HE17–20 (`outputs/scenario/`)

The analyst read the outage notice as a HIGH-confidence scarcity signal with net load rising through HE20 and went
long 50 MW in all four hours. Real 90-day historical VaR95 was **$7,014.64**, far inside the $50,000 limit, so the
schedule **passed on the first risk check** (0 reflection cycles). In reality the thesis was wrong that day: realized
spreads were −22.5 / −14.0 / −4.5 / −54.3 $/MWh (the notice is synthetic), which the backtest below accounts for honestly.

With real price volatility, $50,000 never binds for ≤ 50 MW positions. To exercise the reflection loop,
`gridagent run --var-limit 4000` (`outputs/scenario_tight_limit/`) runs the same scenario under a $4,000 limit:

```
[auditor] tool historical_var -> VaR95 $7,014.64 (limit $4,000)
[router]  REJECT (rejections=1)
[auditor] critique: breach $3014.64; HE19 and HE20 drive the tail; cut them by at least 64%
[formulator] HE17:50MW, HE18:50MW, HE19:15MW, HE20:15MW     (first attempt rejected by validator, retried)
[auditor] tool historical_var -> VaR95 $3,713.12 (limit $4,000)
[router]  PASS -> dispatch (2 risk checks, 1 reflection cycle)
```

### 14-day holdout backtest — 2026-09-08 … 2026-09-21 (`outputs/backtest*/`)

Each day the agents see only look-ahead-free inputs and a generated notice; positions are settled against the real
realized spreads. Benchmark: a naive 50 MW long in every hour.

| | Agent, $50k limit | Agent, $4k limit | Naive 50 MW all hours |
|---|---:|---:|---:|
| Risk-limit compliance | **100%** | **100%** | 100% at $50k / **0%** at $4k |
| Cumulative P&L | $22,704 | $35,814 | $72,416 |
| Sharpe (daily / annualized ×√365) | 0.27 / 5.07 | 0.30 / 5.76 | 0.25 / 4.70 |
| Max drawdown | −$5,040 | −$3,604 | −$24,956 |
| Days traded | 12 / 14 | 9 / 14 | 14 / 14 |
| Reflection cycles (avg) | 0.00 | 0.14 (loop fired on 2 days) | — |
| Fail-safe days / errors | 0 / 0 | 0 / 0 | — |

Reading: the agent captures a third to a half of the naive P&L with about one-fifth of the drawdown and a better
Sharpe ratio, and it never breaches its limit. Nearly all P&L for every strategy comes from the Sep 16–17 price spikes,
and 14 days is far too short a sample for the Sharpe figures to mean much. The 7B model's per-day confidence is noisy
(the two backtests are separate runs and differ in places), which is exactly why sizing is tied to fixed tranches and
risk is enforced in code.

### Edge cases (`gridagent stress`, `outputs/stress/stress_report.md`)

For the 4 × 50 MW scenario schedule:

* **VaR blind spots:** historical VaR95 $7,015, CVaR95 $9,944; bootstrap + jump Monte Carlo VaR95 $7,950 (1.13×).
* **Static data window:** a spring window (Mar–May) gives VaR95 $4,709 versus $7,015 for summer; 10 of 90 summer days
  lost more than the spring VaR.
* **Black swans:** RT at the $5,000 cap is a large *gain* for virtual demand. The dangerous case is a DA scarcity
  premium that never shows up in RT: a DA $2,000 → RT $50 day loses **$390,000 (55.6× historical VaR)**, which no
  look-back window would have flagged.
* **VaR exceptions:** holding this schedule every day from Apr–Nov 2026 gives 17 exceptions in 242 days (7.0% vs the
  expected 5%), so historical VaR is mildly too optimistic for this node.

## Limitations

* Solar is modeled (clear-sky) and the load forecast is persistence; real ERCOT forecasts need API credentials.
* Backtest notices are generated from data, not real ERCOT notices, so they carry no information beyond the forecasts.
* Only `BUY_DA_SELL_RT` (virtual demand) is modeled, as in the case study, even though HB_NORTH spreads were mostly
  negative in this period (virtual supply would often have been the profitable side).
* A 7B local model sometimes writes thin theses or out-of-rule volumes; the validators catch rule violations and force
  retries, but they cannot make the market judgment better.

## Repository layout

```
src/gridagent/
  config.py        constants: node, hours, limits, tranches, cycle cap, model
  data.py          gridstatus fetch, CSV cache, synthetic fallback, windows, look-ahead-free features
  risk.py          historical VaR / CVaR / tail attribution / required cut / Monte Carlo (NumPy, pandas)
  risk_server.py   MCP server (mcp.server.mcpserver.MCPServer, stdio) exposing the risk tools
  risk_client.py   sync MCP client used by the Risk Auditor (tool discovery + calls)
  llm.py           Ollama chat model, structured output with validation/retry, tool calling
  prompts.py       per-node system prompts (CoT, few-shot, ReAct, role, critique-conditioned)
  schemas.py       pydantic handoff payloads
  nodes.py         agent nodes, code-only router, validators, dispatcher, fail-safe
  graph.py         LangGraph wiring + run_pipeline()
  notices.py       case-study request/notice and the generated-notice template
  backtest.py      14-day holdout evaluation
  stress.py        edge-case stress tests
  cli.py           `gridagent` command
  gui.py           Streamlit web GUI (`gridagent gui`)
tests/             pytest suite (scripted LLM for graph routing, real MCP stdio transport, live Ollama check)
data/              cached ERCOT dataset
outputs/           generated results (scenario, backtests, stress)
docs/              proposal, case studies, slides
```
