"""Command line interface:  gridagent {fetch-data,run,backtest,stress,graph,serve-risk}"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import config, notices


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="gridagent", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch-data", help="download ERCOT data via gridstatus and cache it in data/")
    f.add_argument("--refresh", action="store_true", help="re-download even if a cache exists")

    r = sub.add_parser("run", help="run the agentic pipeline once (default: the case-study scenario)")
    r.add_argument("--request", help="natural-language request (default: case-study request)")
    r.add_argument("--var-limit", type=float, help="replace the case-study $50,000 VaR limit")
    r.add_argument("--notice", help="operator notice text (default: case-study notice)")
    r.add_argument("--notice-file", type=Path)
    r.add_argument("--generated-notice", action="store_true", help="generate the notice from that day's data")
    r.add_argument("--out", type=Path, default=config.OUTPUT_DIR / "scenario")

    b = sub.add_parser("backtest", help="14-day holdout backtest")
    b.add_argument("--start", default=config.BACKTEST_START)
    b.add_argument("--end", default=config.BACKTEST_END)
    b.add_argument("--var-limit", type=float, default=config.SCENARIO_VAR_LIMIT)
    b.add_argument("--out", type=Path)

    s = sub.add_parser("stress", help="edge-case stress tests (black swan, static window, Monte Carlo)")
    s.add_argument("--date", default=config.SCENARIO_DATE)
    s.add_argument("--schedule-csv", type=Path)
    s.add_argument("--var-limit", type=float, default=config.SCENARIO_VAR_LIMIT)

    sub.add_parser("graph", help="print the LangGraph as Mermaid")
    sub.add_parser("serve-risk", help="run the Quantitative Risk MCP server on stdio")
    sub.add_parser("gui", help="open the Streamlit web GUI (needs: pip install -e '.[gui]')")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if a.cmd == "fetch-data":
        from . import data

        df = data.load_dataset(refresh=a.refresh)
        print(f"{len(df)} rows {df['date'].min()}..{df['date'].max()} source={df['data_source'].iloc[0]}")
    elif a.cmd == "run":
        from .graph import run_pipeline

        request = a.request or notices.CASE_STUDY_REQUEST
        if a.var_limit:
            if a.request:
                p.error("--var-limit only applies to the default case-study request")
            request = request.replace("$50,000", f"${a.var_limit:,.0f}")
        notice = None if a.generated_notice else (
            a.notice_file.read_text().strip() if a.notice_file else (a.notice or notices.CASE_STUDY_NOTICE)
        )
        state = run_pipeline(request=request, notice=notice, out_dir=a.out)
        print()
        print(Path(state["outputs"]["files"].get("rationale") or state["outputs"]["files"].get("risk_alert")
                   or state["outputs"]["files"]["analysis"]).read_text())
    elif a.cmd == "backtest":
        from .backtest import run_backtest

        run_backtest(a.start, a.end, var_limit=a.var_limit, out_dir=a.out)
    elif a.cmd == "stress":
        from .stress import run_stress

        print(json.dumps(run_stress(a.date, a.schedule_csv, a.var_limit), indent=1))
    elif a.cmd == "graph":
        from .graph import build_graph
        from .nodes import Pipeline

        print(build_graph(Pipeline(None, None, None, Path("."))).get_graph().draw_mermaid())
    elif a.cmd == "gui":
        import subprocess
        import sys

        gui = Path(__file__).with_name("gui.py")
        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(gui)]))
    elif a.cmd == "serve-risk":
        from .risk_server import main as serve

        serve()


if __name__ == "__main__":
    main()
