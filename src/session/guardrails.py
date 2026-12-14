"""
Session guardrails — call timeouts, idle detection, PII redaction, and cost caps.
All checks run server-side, independent of the S2S provider.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Callable, Coroutine, Optional

logger = logging.getLogger(__name__)

# ── PII Redaction ─────────────────────────────────────────────────────────────

_PII_PATTERNS = [
    # 10-digit Indian mobile numbers
    (re.compile(r"\b[6-9]\d{9}\b"), "[PHONE]"),
    # Email addresses
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b"), "[EMAIL]"),
    # Credit / debit card numbers (13-19 digits, with optional spaces/dashes)
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    # UPI IDs
    (re.compile(r"\b[\w.+-]+@[a-zA-Z]+\b"), "[UPI]"),
]


def redact_pii(text: str) -> str:
    """Remove PII from a transcript before writing to logs."""
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ── Cost Cap ──────────────────────────────────────────────────────────────────

class CostCapError(Exception):
    pass


# ── Session Watchdog ──────────────────────────────────────────────────────────

OnNudge = Callable[[], Coroutine]
OnExpire = Callable[[], Coroutine]


class SessionWatchdog:
    """
    Tracks three time-based guardrails for a single call:
      1. Idle timeout — nudge caller after silence, disconnect after max nudges.
      2. Max call duration — hard cutoff to prevent runaway billing.
      3. Session expiry warning — notify before the S2S provider's own limit.

    All callbacks are async coroutines supplied by the call session.
    """

    def __init__(
        self,
        *,
        max_call_duration_s: int = 600,
        idle_nudge_after_s: int = 15,
        max_idle_nudges: int = 2,
        session_expiry_warning_s: int = 540,     # warn at 9 min if max is 10 min
        on_idle_nudge: Optional[OnNudge] = None,
        on_max_duration: Optional[OnExpire] = None,
        on_expiry_warning: Optional[OnExpire] = None,
    ) -> None:
        self._max_duration = max_call_duration_s
        self._idle_timeout = idle_nudge_after_s
        self._max_nudges = max_idle_nudges
        self._expiry_warn = session_expiry_warning_s

        self._on_idle_nudge = on_idle_nudge
        self._on_max_duration = on_max_duration
        self._on_expiry_warning = on_expiry_warning

        self._call_start = time.monotonic()
        self._last_activity = time.monotonic()
        self._nudge_count = 0
        self._expiry_warned = False
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._tick(), name="session_watchdog")

    def stop(self) -> None:
        if self._task:
            self._task.cancel()

    def mark_activity(self) -> None:
        """Reset the idle timer — call on any caller speech or input."""
        self._last_activity = time.monotonic()
        self._nudge_count = 0

    async def _tick(self) -> None:
        try:
            while True:
                await asyncio.sleep(1.0)
                now = time.monotonic()
                elapsed_total = now - self._call_start
                idle_s = now - self._last_activity

                # Hard max duration
                if elapsed_total >= self._max_duration:
                    logger.info("guardrail_max_duration elapsed=%.0fs", elapsed_total)
                    if self._on_max_duration:
                        await self._on_max_duration()
                    return

                # Expiry warning
                if not self._expiry_warned and elapsed_total >= self._expiry_warn:
                    self._expiry_warned = True
                    logger.info("guardrail_expiry_warning elapsed=%.0fs", elapsed_total)
                    if self._on_expiry_warning:
                        await self._on_expiry_warning()

                # Idle nudge
                if idle_s >= self._idle_timeout:
                    if self._nudge_count >= self._max_nudges:
                        logger.info("guardrail_idle_disconnect nudges=%d", self._nudge_count)
                        if self._on_max_duration:
                            await self._on_max_duration()
                        return
                    self._nudge_count += 1
                    self._last_activity = now   # reset so next nudge is delayed
                    logger.info("guardrail_idle_nudge count=%d", self._nudge_count)
                    if self._on_idle_nudge:
                        await self._on_idle_nudge()

        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("watchdog_error")
