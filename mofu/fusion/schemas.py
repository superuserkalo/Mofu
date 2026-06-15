"""Structured schema for judge output."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Position(BaseModel):
    model: str = ""
    claim: str = ""


class Contradiction(BaseModel):
    topic: str = ""
    positions: list[Position] = Field(default_factory=list)


class UniqueInsight(BaseModel):
    model: str = ""
    insight: str = ""


class JudgeAnalysis(BaseModel):
    consensus: list[str] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    unique_insights: list[UniqueInsight] = Field(default_factory=list)
    risks_or_blind_spots: list[str] = Field(default_factory=list)
    recommended_answer_plan: list[str] = Field(default_factory=list)
    confidence: str = "medium"


# The schema we ask the judge to emit, embedded into its prompt.
JUDGE_JSON_SCHEMA = """\
{
  "consensus": ["..."],
  "contradictions": [
    {
      "topic": "...",
      "positions": [
        { "model": "...", "claim": "..." }
      ]
    }
  ],
  "unique_insights": [
    { "model": "...", "insight": "..." }
  ],
  "risks_or_blind_spots": ["..."],
  "recommended_answer_plan": ["..."],
  "confidence": "low | medium | high"
}"""
