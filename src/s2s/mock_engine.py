"""
Deterministic mock S2S engine for offline development and CI testing.

Simulates realistic event timing so the full gateway, session state machine,
tool execution, barge-in, guardrails, and UI can be developed and tested
without any cloud API keys or GPU hardware.

Behaviour:
  - Greeting is emitted on connect.
  - Every audio frame received is "heard"; after a configurable silence gap
    a scripted response is returned.
  - Tool calls are triggered by keyword detection in a fake transcript.
  - Barge-in (CancelResponse) is honoured immediately.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import time
import uuid
from typing import Any, AsyncIterator, Optional

from .base import (
    AssistantTranscript,
    AudioDeltaOut,
    AudioFrameIn,
    CancelResponse,
    CommitTurn,
    EngineError,
    S2SCommand,
    S2SEngine,
    S2SEvent,
    SessionReady,
    SpeechStarted,
    SpeechStopped,
    ToolCallRequested,
    TruncateItem,
    ToolResultIn,
    TurnCompleted,
    UserTranscript,
)

logger = logging.getLogger(__name__)

# ── Silence (zero-energy) PCM16 audio helper ──────────────────────────────────

def _silence_chunk(sample_rate: int = 24000, duration_ms: int = 100) -> bytes:
    num_samples = int(sample_rate * duration_ms / 1000)
    return struct.pack(f"<{num_samples}h", *([0] * num_samples))


def _tone_chunk(sample_rate: int = 24000, duration_ms: int = 100, freq_hz: float = 440.0) -> bytes:
    """Simple sine tone to simulate bot speech audio."""
    import math
    num_samples = int(sample_rate * duration_ms / 1000)
    samples = [
        int(16000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        for i in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


# ── Scripted scenarios ────────────────────────────────────────────────────────

_GREETING = (
    "Hello! Thank you for calling ShopEasy customer care. "
    "I'm Priya, your AI assistant. How may I help you today?"
)

_SCRIPTS: list[tuple[list[str], str, Optional[dict]]] = [
    # (trigger keywords, text response, optional tool_call)
    (["order", "status", "where"], "Let me pull that up for you.", {
        "name": "verify_customer",
        "arguments": {"order_id": "ORD-1001", "phone_last4": "1234"},
    }),
    (["return", "refund", "send back"], "Sure, let me check your return eligibility.", {
        "name": "verify_customer",
        "arguments": {"order_id": "ORD-1001", "phone_last4": "1234"},
    }),
    (["cancel"], "I can help with that. Let me verify your identity first.", {
        "name": "verify_customer",
        "arguments": {"order_id": "ORD-1003", "phone_last4": "9012"},
    }),
    (["policy", "shipping", "returns policy", "how long"], "Let me look that up.", {
        "name": "search_policy",
        "arguments": {"query": "return policy"},
    }),
    (["human", "agent", "representative", "angry", "frustrated"], "Connecting you to an agent.", {
        "name": "escalate_to_human",
        "arguments": {"reason": "caller requested human", "sentiment": "frustrated", "summary": "Mock escalation"},
    }),
]


class MockS2SEngine(S2SEngine):
    """
    Offline mock engine. Useful for local dev without API keys.
    Set S2S_PROVIDER=mock in .env to activate.
    """

    def __init__(self, response_delay_ms: int = 500) -> None:
        self._delay = response_delay_ms / 1000.0
        self._queue: asyncio.Queue[S2SEvent] = asyncio.Queue()
        self._connected = False
        self._cancelled = False
        self._audio_buffer: list[bytes] = []
        self._speech_active = False
        self._recv_task: Optional[asyncio.Task] = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        self._connected = True
        session_id = f"mock-{uuid.uuid4().hex[:8]}"
        await self._queue.put(SessionReady(session_id=session_id))
        logger.info("mock_s2s_connected session_id=%s", session_id)
        # Emit greeting after a brief startup delay
        asyncio.create_task(self._emit_greeting())

    async def _emit_greeting(self) -> None:
        await asyncio.sleep(0.3)
        await self._emit_speech(_GREETING)

    async def disconnect(self) -> None:
        self._connected = False
        if self._recv_task:
            self._recv_task.cancel()
        logger.info("mock_s2s_disconnected")

    async def send(self, command: S2SCommand) -> None:
        if isinstance(command, AudioFrameIn):
            # Collect audio; in a real engine VAD runs here
            self._audio_buffer.append(command.data)
            if not self._speech_active and len(self._audio_buffer) > 3:
                self._speech_active = True
                await self._queue.put(SpeechStarted())

        elif isinstance(command, CommitTurn):
            if self._speech_active:
                self._speech_active = False
                await self._queue.put(SpeechStopped())
            asyncio.create_task(self._process_turn())

        elif isinstance(command, CancelResponse):
            self._cancelled = True
            logger.debug("mock_barge_in offset_ms=%d", command.playback_offset_ms)

        elif isinstance(command, TruncateItem):
            logger.debug("mock_truncate item_id=%s end_ms=%d", command.item_id, command.audio_end_ms)

        elif isinstance(command, ToolResultIn):
            asyncio.create_task(self._respond_to_tool(command))

    async def _process_turn(self) -> None:
        self._cancelled = False
        await asyncio.sleep(self._delay)

        # Fake transcription
        fake_text = "My order status please"
        item_id = f"item-{uuid.uuid4().hex[:6]}"
        await self._queue.put(UserTranscript(text=fake_text, item_id=item_id, is_final=True))

        # Match a script
        matched_text, tool_call = _GREETING, None
        for triggers, response, tc in _SCRIPTS:
            if any(kw in fake_text.lower() for kw in triggers):
                matched_text, tool_call = response, tc
                break

        if tool_call:
            call_id = f"call-{uuid.uuid4().hex[:8]}"
            await self._queue.put(ToolCallRequested(
                call_id=call_id,
                tool_name=tool_call["name"],
                arguments=tool_call["arguments"],
                item_id=item_id,
            ))
        else:
            await self._emit_speech(matched_text)

    async def _respond_to_tool(self, cmd: ToolResultIn) -> None:
        await asyncio.sleep(0.2)
        result_summary = cmd.result.get("message", "Done.")
        await self._emit_speech(result_summary)

    async def _emit_speech(self, text: str) -> None:
        if self._cancelled:
            self._cancelled = False
            return
        item_id = f"item-{uuid.uuid4().hex[:6]}"
        response_id = f"resp-{uuid.uuid4().hex[:6]}"

        # Emit incremental transcript chunks
        words = text.split()
        chunk_size = max(1, len(words) // 4)
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            await self._queue.put(AssistantTranscript(text=chunk + " ", item_id=item_id, is_final=False))
            await asyncio.sleep(0.05)

        await self._queue.put(AssistantTranscript(text=text, item_id=item_id, is_final=True))

        # Emit fake audio (10 chunks of 100 ms each = ~1 s)
        for _ in range(10):
            if self._cancelled:
                break
            audio = _tone_chunk(duration_ms=100)
            await self._queue.put(AudioDeltaOut(data=audio, item_id=item_id, response_id=response_id))
            await asyncio.sleep(0.05)

        await self._queue.put(TurnCompleted(
            response_id=response_id,
            input_audio_tokens=120,
            output_audio_tokens=180,
            estimated_cost_usd=0.00006,
        ))
        self._audio_buffer.clear()

    async def events(self) -> AsyncIterator[S2SEvent]:  # type: ignore[override]
        while True:
            yield await self._queue.get()
