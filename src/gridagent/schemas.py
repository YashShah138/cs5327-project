"""Typed handoff payloads between nodes (pydantic). LLM outputs are parsed into these."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Side = Literal["BUY_DA_SELL_RT", "NEUTRAL"]
Bias = Literal["VIRTUAL_DEMAND", "NEUTRAL"]
Confidence = Literal["HIGH", "MEDIUM", "LOW"]


# ---- Step 1: Intake Router ------------------------------------------------------------
class JobSpec(BaseModel):
    task: Literal["VIRTUAL_BID_SCHEDULE", "ANALYSIS_ONLY"] = Field(
        description="VIRTUAL_BID_SCHEDULE if the user wants positions/bids; ANALYSIS_ONLY if they only want analysis"
    )
    node: str = Field(description="Pricing node, e.g. HB_NORTH")
    date: str = Field(description="Operating date as YYYY-MM-DD")
    target_hours: list[int] = Field(description="Hours ending to trade, e.g. [17, 18, 19, 20]")
    var_limit_usd: float = Field(gt=0, description="Maximum portfolio VaR in US dollars")
    var_confidence: float = Field(gt=0.5, lt=1.0, description="VaR confidence level, e.g. 0.95")

    @field_validator("target_hours")
    @classmethod
    def _hours(cls, v: list[int]) -> list[int]:
        if not v or any(not 1 <= h <= 24 for h in v):
            raise ValueError("target_hours must be non-empty hour-ending values in 1..24")
        return sorted(set(v))

    @field_validator("date")
    @classmethod
    def _date(cls, v: str) -> str:
        import datetime as dt

        dt.date.fromisoformat(v)
        return v


# ---- Step 2: Market Analyst -----------------------------------------------------------
class HourBias(BaseModel):
    hour: int
    bias: Bias


class MarketThesisLLM(BaseModel):
    reasoning_steps: list[str] = Field(
        description="Step-by-step physical reasoning (outage, reserves, solar, net load, DAM timing). No price math."
    )
    market_thesis: str = Field(description="One sentence explaining the physical driver of the expected RT vs DA move (do not just restate the trade)")
    directional_bias: list[HourBias] = Field(description="One entry per target hour")
    confidence: Confidence


class MarketThesis(BaseModel):
    target_hours: list[int]
    market_thesis: str
    directional_bias: dict[str, Bias]
    confidence: Confidence
    reasoning_steps: list[str] = []


# ---- Step 3 / 6: Strategy Formulator --------------------------------------------------
class Bid(BaseModel):
    hour: int
    side: Side
    volume_mw: float = Field(ge=0)


class BidSchedule(BaseModel):
    bids: list[Bid]
    planning_notes: str = Field(default="", description="Short note on how volumes were chosen")

    def volumes(self) -> dict[int, float]:
        return {b.hour: b.volume_mw for b in self.bids}


# ---- Step 5: Auditor critique ---------------------------------------------------------
class Critique(BaseModel):
    critique: str = Field(description="Actionable revision instruction for the Strategy Formulator")
    hours_to_cut: list[int] = Field(description="Hours whose volume should be reduced")
    min_cut_pct: float = Field(ge=0, le=100, description="Minimum percentage cut for those hours")


# ---- Step 8: Dispatcher ---------------------------------------------------------------
class Rationale(BaseModel):
    rationale: str = Field(description="3-5 sentence plain-text rationale for the final schedule")
