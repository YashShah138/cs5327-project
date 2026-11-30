"""Central configuration. Every hard constant the pipeline relies on lives here."""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (src/gridagent/config.py -> repo). Overridable for tests / installs.
REPO_ROOT = Path(os.getenv("GRIDAGENT_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("GRIDAGENT_DATA_DIR", REPO_ROOT / "data"))
OUTPUT_DIR = Path(os.getenv("GRIDAGENT_OUTPUT_DIR", REPO_ROOT / "outputs"))

# Market scope
NODE = "HB_NORTH"
TIMEZONE = "US/Central"
DATA_YEAR = 2026
SCENARIO_DATE = "2026-09-21"
SCENARIO_HOURS = [17, 18, 19, 20]
SCENARIO_VAR_LIMIT = 50_000.0

# ERCOT market bounds ($/MWh). Used by stress tests and the Monte Carlo spread clip.
ERCOT_PRICE_CAP = 5_000.0
ERCOT_PRICE_FLOOR = -250.0

# Risk engine
WINDOW_DAYS = 90  # rolling look-back of daily scenarios (revised case study)
VAR_CONFIDENCE = 0.95
HIGH_NET_LOAD_QUANTILE = 2 / 3  # "high-net-load days" = top tercile of the window

# Agent house rules
TRANCHES_MW = {"HIGH": 50.0, "MEDIUM": 25.0, "LOW": 0.0}
MAX_VOLUME_MW = 50.0
VOLUME_STEP_MW = 5.0
MAX_REFLECTION_CYCLES = 3  # third failed risk check -> fail-safe (all positions 0 MW)

# LLM (open-source model served locally by Ollama)
OLLAMA_MODEL = os.getenv("GRIDAGENT_MODEL", "qwen2.5:7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"
LLM_SEED = 42
LLM_NUM_CTX = 8192

# Backtest
BACKTEST_START = "2026-09-08"
BACKTEST_END = "2026-09-21"
