"""
Latency and cost telemetry helpers.

In POC mode: in-memory counters exposed via /metrics HTTP endpoint.
In production: emit to OpenTelemetry OTLP endpoint (Azure Monitor / Datadog).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from statistics import mean, quantiles
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class LatencySample:
    call_id: str
    vad_to_first_audio_ms: int    # SpeechStopped → first AudioDeltaOut
    turn_total_ms: int
    was_barge_in: bool
    timestamp: float = field(default_factory=time.monotonic)


class TelemetryCollector:
    """Lightweight in-memory metrics store for the POC."""

    _MAX_SAMPLES = 1000

    def __init__(self) -> None:
        self._samples: deque[LatencySample] = deque(maxlen=self._MAX_SAMPLES)
        self._active_calls: int = 0
        self._total_calls: int = 0
        self._total_cost_usd: float = 0.0
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0

    def record_latency(self, sample: LatencySample) -> None:
        self._samples.append(sample)

    def record_call_start(self) -> None:
        self._active_calls += 1
        self._total_calls += 1

    def record_call_end(self, cost_usd: float, input_tokens: int, output_tokens: int) -> None:
        self._active_calls = max(0, self._active_calls - 1)
        self._total_cost_usd += cost_usd
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens

    def get_latency_percentiles(self) -> dict:
        if not self._samples:
            return {}
        values = [s.vad_to_first_audio_ms for s in self._samples]
        p = quantiles(values, n=20)  # 5th, 10th, … 95th percentile
        return {
            "p50_ms": int(p[9]),    # 50th
            "p95_ms": int(p[18]),   # 95th
            "mean_ms": int(mean(values)),
            "samples": len(values),
        }

    def get_summary(self) -> dict:
        return {
            "active_calls": self._active_calls,
            "total_calls": self._total_calls,
            "total_cost_usd": round(self._total_cost_usd, 4),
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "latency": self.get_latency_percentiles(),
        }


# Module-level singleton
_collector: Optional[TelemetryCollector] = None


def get_telemetry() -> TelemetryCollector:
    global _collector
    if _collector is None:
        _collector = TelemetryCollector()
    return _collector
