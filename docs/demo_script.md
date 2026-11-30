# Screen Recording Flow (~8 minutes)

Live narration plays over the video in class, so record slightly slower than feels natural.
Each example follows the required **Input → Trace → Output** structure.

## Before recording (not on camera)

```bash
cd ~/Downloads/college/semester7/agenticAI/cs5327-project
brew services start ollama
ollama list                              # confirm qwen2.5:7b is present
.venv/bin/pytest -q                      # expect: 30 passed
.venv/bin/gridagent run > /dev/null      # warm-up so recorded runs are faster
clear
```

- Increase the terminal font size and use a dark theme.
- Close notifications.

---

## 0:00–0:45 · Architecture

```bash
.venv/bin/gridagent graph
```

**Say:** "This is the compiled LangGraph. Each node is an agent or a code step. The conditional edges after
the router are the PASS, REJECT and fail-safe branches. The loop from critique back to formulator is the
reflection cycle."

---

## 0:45–3:45 · Example 1: case-study scenario ($50,000 limit → PASS)

### Input

```bash
.venv/bin/python -c "from gridagent.notices import *; print('REQUEST:', CASE_STUDY_REQUEST); print(); print('NOTICE:', CASE_STUDY_NOTICE)"
```

**Say:** "The input is a natural-language request for HE17–20 on Sep 21, 2026 with a $50,000 95% VaR limit,
plus an operator notice about a 1,200 MW forced outage during a heat event."

### Run (live trace, ~40 s)

```bash
.venv/bin/gridagent run --out outputs/demo1
```

Narrate each line as it appears:

| Log line | What to say |
|---|---|
| `[intake]` | "Structured output. The LLM turns the text into a job spec, and code checks that the $50k limit actually appears in the request." |
| `[analyst]` | "Chain of thought over D−1 load, modeled solar, and where net load ranks against the last 90 days. The output is an hourly thesis." |
| `[formulator]` | "Few-shot prompting. It must choose 0, 25 or 50 MW per hour." |
| `[auditor]` | "ReAct. The LLM chooses to call the `historical_var` tool on our MCP server. The VaR is computed by code over 90 days of real ERCOT spreads." |
| `[router] PASS` | "The router is plain Python, not an LLM. The VaR is about $7k against the $50k limit, so it passes on the first check." |
| `[dispatcher]` | "It writes the bids, the rationale and the audit trail." |

### Trace detail

```bash
.venv/bin/python -c "
import json; ev=json.load(open('outputs/demo1/audit_trail.json'))['events']
for e in ev: print(e['step'], '->', e['node'])
a=next(e for e in ev if e['node']=='market_analyst'); print('\nANALYST REASONING:'); [print(' -',s) for s in a['payload']['reasoning_steps']]
r=next(e for e in ev if e['node']=='risk_auditor'); print('\nTOOL CALL:', json.dumps(r['react']['llm_tool_calls'][0]['args']))"
```

**Say:** "Every step is saved to an audit trail. Here are the analyst's reasoning steps and the exact arguments
the LLM passed to the MCP tool."

### Output

```bash
cat outputs/demo1/recommended_bids.csv
cat outputs/demo1/summary.json
clear
```

**Say:** "The final bids per hour, with VaR, CVaR and expected P&L. The rationale may only quote numbers that
appear in the tool's output."

---

## 3:45–6:45 · Example 2: tight $4,000 limit (reflection loop)

### Input

**Say:** "It's the same request and notice. On real data the $50k limit never binds, so we tighten the
limit to $4,000 to force the loop."

### Run (live trace, ~55 s)

```bash
.venv/bin/gridagent run --var-limit 4000 --out outputs/demo2
```

| Log line | What to say |
|---|---|
| 1st `[router] REJECT` | "VaR is about $7k against $4k, so it's rejected." |
| `[auditor] critique` | "The critique names the hours driving the tail loss, here HE19 and HE20, and the minimum cut computed by code." |
| 2nd `[formulator]` | "The revision may only cut the flagged hours, in 5 MW steps, and can never increase. Code checks that." |
| 2nd `[router] PASS` | "Now about $3.7k, which passes after one reflection cycle." |

### Trace detail

```bash
.venv/bin/python -c "
import json; ev=json.load(open('outputs/demo2/audit_trail.json'))['events']
for e in ev: print(e['step'], '->', e['node'], '|', e['payload'].get('verdict',''), e['payload'].get('critique',''))"
```

**Say:** "The route was REJECT, then critique, then revision, then PASS."

### Output

```bash
cat outputs/demo2/recommended_bids.csv
cat outputs/demo2/rationale.txt
clear
```

**Say:** "HE19 and HE20 dropped from 50 to 15 MW. If it had failed three times, the fail-safe would set every
bid to 0 MW and write a risk alert. That path is covered by our tests."

---

## 6:45–8:00 · Results

```bash
cat outputs/backtest/backtest_summary.json
cat outputs/stress/stress_report.md
```

**Say:**
- "We backtested 14 out-of-sample days, Sep 8–21. Compliance with the risk limit was 100%."
- "At the $4k limit the agent made $35.8k with a −$3.6k maximum drawdown. A naive 50 MW strategy made more ($72k) but had a −$25k drawdown and breaks the $4k limit every day."
- "The stress tests show the limits of historical VaR. Monte Carlo VaR came out at $7.9k against $7.0k historical, and a DA-premium collapse would cost 55× the VaR."

---

## Backup and cleanup

- **No REJECT in Example 2?** The model's output varies between runs. Re-record that segment, or `cat` the saved
  run in `outputs/scenario_tight_limit/` instead.
- **Optional LangSmith visual trace.** Set these before the runs. Note that this sends prompts and data to LangSmith:
  `export LANGSMITH_TRACING=true LANGSMITH_API_KEY=<key> LANGSMITH_PROJECT=cs5327-demo`
- **After recording:** `rm -rf outputs/demo1 outputs/demo2`
