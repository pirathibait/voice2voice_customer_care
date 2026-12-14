"""
Unit tests for session guardrails — PII redaction and watchdog logic.
"""

from __future__ import annotations

import asyncio

import pytest

from src.session.guardrails import SessionWatchdog, redact_pii


# ── PII Redaction ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,should_contain", [
    ("My phone is 9876543210", "[PHONE]"),
    ("Email: user@example.com", "[EMAIL]"),
    ("UPI: user@okicici", "[UPI]"),
])
def test_pii_redaction(text, should_contain):
    result = redact_pii(text)
    assert should_contain in result
    assert text != result   # original PII was replaced


def test_no_pii_unchanged():
    text = "I want to check my order status"
    assert redact_pii(text) == text


# ── Watchdog ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_idle_nudge_fires():
    nudge_calls = []

    async def on_nudge():
        nudge_calls.append(True)

    wd = SessionWatchdog(
        max_call_duration_s=60,
        idle_nudge_after_s=1,     # very short for testing
        max_idle_nudges=3,
        on_idle_nudge=on_nudge,
    )
    wd.start()
    await asyncio.sleep(1.5)
    wd.stop()
    assert len(nudge_calls) >= 1


@pytest.mark.asyncio
async def test_max_duration_fires():
    ended = []

    async def on_end():
        ended.append(True)

    wd = SessionWatchdog(
        max_call_duration_s=1,    # 1 second max
        idle_nudge_after_s=999,
        max_idle_nudges=99,
        on_max_duration=on_end,
    )
    wd.start()
    await asyncio.sleep(1.5)
    wd.stop()
    assert len(ended) >= 1


@pytest.mark.asyncio
async def test_activity_resets_nudge():
    nudge_calls = []

    async def on_nudge():
        nudge_calls.append(True)

    wd = SessionWatchdog(
        max_call_duration_s=60,
        idle_nudge_after_s=1,
        max_idle_nudges=3,
        on_idle_nudge=on_nudge,
    )
    wd.start()
    await asyncio.sleep(0.5)
    wd.mark_activity()   # reset before nudge fires
    await asyncio.sleep(0.3)
    wd.stop()
    # No nudge should have fired (activity reset the timer)
    assert len(nudge_calls) == 0
