"""
Integration smoke test for the Mock S2S engine.
Verifies that the engine produces the correct event sequence
(SessionReady → AudioDeltaOut → TurnCompleted) without any cloud calls.
"""

from __future__ import annotations

import asyncio

import pytest

from src.s2s.mock_engine import MockS2SEngine
from src.s2s.base import (
    AudioFrameIn,
    CommitTurn,
    SessionReady,
    AudioDeltaOut,
    TurnCompleted,
)


async def _collect_events(engine: MockS2SEngine, count: int, timeout: float = 5.0):
    events = []
    async for ev in engine.events():
        events.append(ev)
        if len(events) >= count:
            break
    return events


@pytest.mark.asyncio
async def test_session_ready_on_connect():
    engine = MockS2SEngine(response_delay_ms=50)
    await engine.connect()
    # First event must be SessionReady
    ev = await asyncio.wait_for(engine._queue.get(), timeout=3.0)
    assert isinstance(ev, SessionReady)
    assert ev.session_id.startswith("mock-")
    await engine.disconnect()


@pytest.mark.asyncio
async def test_greeting_audio_emitted():
    engine = MockS2SEngine(response_delay_ms=50)
    await engine.connect()

    audio_events = []
    deadline = asyncio.get_event_loop().time() + 4.0

    async for ev in engine.events():
        if isinstance(ev, AudioDeltaOut):
            audio_events.append(ev)
        if isinstance(ev, TurnCompleted):
            break
        if asyncio.get_event_loop().time() > deadline:
            break

    assert len(audio_events) > 0, "Expected at least one AudioDeltaOut from greeting"
    await engine.disconnect()


@pytest.mark.asyncio
async def test_turn_completed_after_commit():
    engine = MockS2SEngine(response_delay_ms=100)
    await engine.connect()

    # Drain greeting
    await asyncio.sleep(0.5)

    # Simulate a user turn
    fake_audio = b"\x00\x00" * 2400   # 100 ms of silence
    for _ in range(3):
        await engine.send(AudioFrameIn(data=fake_audio))
    await engine.send(CommitTurn())

    # Collect until TurnCompleted
    completed = False
    deadline = asyncio.get_event_loop().time() + 5.0
    async for ev in engine.events():
        if isinstance(ev, TurnCompleted):
            completed = True
            break
        if asyncio.get_event_loop().time() > deadline:
            break

    assert completed
    await engine.disconnect()
