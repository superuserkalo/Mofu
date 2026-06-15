"""SQLite-backed trace store (metadata only).

Privacy: traces store *metadata only* — model names, status, latency, usage,
approximate cost. Never prompts, outputs, or API keys.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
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


def default_trace_path() -> Path:
    return Path.home() / ".mofu" / "traces.sqlite"


class TraceStore:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_trace_path()
        self._ensure()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure(self) -> None:
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(CREATE_TABLE)

    def writable(self) -> bool:
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute(CREATE_TABLE)
            return True
        except Exception:
            return False

    def write(self, trace: Trace) -> None:
        row = trace.to_dict()
        row["panel_models"] = json.dumps(row["panel_models"])
        row["per_model"] = json.dumps(row["per_model"])
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    request_id, timestamp, virtual_model, mode, panel_models,
                    judge_model, synthesizer_model, latency_ms, per_model,
                    approx_cost, final_status, error_summary
                ) VALUES (
                    :request_id, :timestamp, :virtual_model, :mode, :panel_models,
                    :judge_model, :synthesizer_model, :latency_ms, :per_model,
                    :approx_cost, :final_status, :error_summary
                )
                """,
                row,
            )

    def recent(self, limit: int = 50) -> list[dict]:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "SELECT * FROM traces ORDER BY timestamp DESC LIMIT ?", (limit,)
            )
            out = []
            for r in cur.fetchall():
                d = dict(r)
                d["panel_models"] = json.loads(d.get("panel_models") or "[]")
                d["per_model"] = json.loads(d.get("per_model") or "[]")
                out.append(d)
            return out
