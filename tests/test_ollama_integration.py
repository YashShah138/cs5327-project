"""Live checks against the local Ollama model. Skipped when Ollama is not running.

The intake call must parse the case-study request into a virtual-bid job for 2026-09-21,
hours ending 17 to 20, with a $50,000 95% VaR limit.
"""

import pytest

from gridagent import notices
from gridagent.llm import LLM, LLMUnavailable, check_ollama
from gridagent.nodes import validate_job
from gridagent.schemas import JobSpec
from gridagent import prompts

try:
    check_ollama()
    AVAILABLE = True
except LLMUnavailable:
    AVAILABLE = False

pytestmark = [pytest.mark.ollama, pytest.mark.skipif(not AVAILABLE, reason="Ollama/model not available")]


def test_intake_parses_case_study_request():
    req = notices.CASE_STUDY_REQUEST
    job = LLM().structured(JobSpec, prompts.INTAKE_SYSTEM, f"Request:\n{req}", validate=lambda j: validate_job(j, req))
    assert job.task == "VIRTUAL_BID_SCHEDULE"
    assert job.date == "2026-09-21" and job.target_hours == [17, 18, 19, 20]
    assert job.var_limit_usd == 50000 and job.var_confidence == 0.95
