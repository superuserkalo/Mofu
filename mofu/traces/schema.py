"""Trace record shape + SQLite DDL.

Privacy: traces store *metadata only* — model names, status, latency, usage,
approximate cost. Never prompts, outputs, or API keys.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CREATE_TABLE = """\
CREATE TABLE IF NOT EXISTS traces (
    request_id        TEXT PRIMARY KEY,
    timestamp         REAL NOT NULL,
    virtual_model     TEXT,
    mode              TEXT,
    panel_models      TEXT,   -- JSON list
    judge_model       TEXT,
    synthesizer_model TEXT,
    latency_ms        INTEGER,
    per_model         TEXT,   -- JSON list of {model, ok, latency_ms, reason}
    approx_cost       REAL,
    final_status      TEXT,
    error_summary     TEXT
);
"""


@dataclass
class Trace:
    request_id: str
    timestamp: float
    virtual_model: str
    mode: str  # "direct" | "fusion"
    panel_models: list[str] = field(default_factory=list)
    judge_model: str | None = None
    synthesizer_model: str | None = None
    latency_ms: int = 0
    per_model: list[dict[str, Any]] = field(default_factory=list)
    approx_cost: float = 0.0
    final_status: str = "ok"
    error_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
