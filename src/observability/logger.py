"""
Structured JSONL audit logger + per-turn telemetry.

Each call produces one JSONL file:  logs/audit/<call_id>.jsonl
Each line is one TurnRecord (JSON-serializable).

In production: replace file writes with async writes to Postgres / Blob Storage,
and push telemetry events to an OpenTelemetry OTLP endpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRecord:
    name: str
    call_id: str
    latency_ms: int
    status: str   # "success" | "error" | "auth_denied"


@dataclass
class TurnRecord:
    call_id: str
    turn_id: str
    provider: str
    user_transcript: str
    assistant_transcript: str
    turn_total_ms: int
    input_audio_tokens: int = 0
    output_audio_tokens: int = 0
    estimated_cost_usd: float = 0.0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    was_interrupted: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class CallSummary:
    call_id: str
    provider: str
    start_time: str
    end_time: str
    duration_s: float
    total_turns: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    escalated: bool
    end_reason: str


class AuditLogger:
    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        self._turns: list[TurnRecord] = []
        self._start_time = time.monotonic()
        self._start_iso = datetime.now(timezone.utc).isoformat()
        self._log_path: Optional[Path] = None
        self._setup_log_dir()

    def _setup_log_dir(self) -> None:
        from ..config import get_settings
        base = Path(get_settings().audit_log_path)
        base.mkdir(parents=True, exist_ok=True)
        self._log_path = base / f"{self.call_id}.jsonl"

    async def write_turn(self, record: TurnRecord) -> None:
        self._turns.append(record)
        await asyncio.to_thread(self._append_line, asdict(record))
        logger.debug(
            "turn_logged call=%s turn=%s cost=$%.5f tokens_in=%d tokens_out=%d",
            record.call_id,
            record.turn_id,
            record.estimated_cost_usd,
            record.input_audio_tokens,
            record.output_audio_tokens,
        )

    def _append_line(self, record_dict: dict) -> None:
        try:
            with open(self._log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record_dict, default=str) + "\n")
        except Exception:
            logger.exception("audit_write_error call_id=%s", self.call_id)

    async def flush(self) -> None:
        """Write call summary as the final line of the JSONL file."""
        end_time = datetime.now(timezone.utc).isoformat()
        duration_s = time.monotonic() - self._start_time
        summary = CallSummary(
            call_id=self.call_id,
            provider=self._turns[0].provider if self._turns else "unknown",
            start_time=self._start_iso,
            end_time=end_time,
            duration_s=round(duration_s, 2),
            total_turns=len(self._turns),
            total_input_tokens=sum(t.input_audio_tokens for t in self._turns),
            total_output_tokens=sum(t.output_audio_tokens for t in self._turns),
            total_cost_usd=round(sum(t.estimated_cost_usd for t in self._turns), 6),
            escalated=any("escalate" in str(t.tool_calls) for t in self._turns),
            end_reason="normal",
        )
        await asyncio.to_thread(self._append_line, {"_type": "call_summary", **asdict(summary)})
        logger.info(
            "call_summary call_id=%s turns=%d cost=$%.4f duration=%.1fs",
            self.call_id,
            summary.total_turns,
            summary.total_cost_usd,
            summary.duration_s,
        )
