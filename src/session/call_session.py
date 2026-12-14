"""
Core call orchestration — the central state machine for one active call.

One CallSession is created per WebSocket connection. It:
  - Owns the S2S engine connection and lifecycle.
  - Routes audio frames from the caller to the engine.
  - Routes audio deltas from the engine back to the caller.
  - Intercepts tool call requests, executes them server-side, and returns results.
  - Enforces barge-in truncation with accurate playback offsets.
  - Runs the session watchdog for idle/max-duration guardrails.
  - Writes per-turn audit log records.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from enum import Enum, auto
from typing import Any, Callable, Coroutine, Optional

from ..config import get_settings
from ..domain.prompts import (
    ESCALATION_BRIDGE_TEXT,
    IDLE_NUDGE_FINAL_TEXT,
    IDLE_NUDGE_TEXT,
    SESSION_EXPIRY_WARNING_TEXT,
)
from ..domain.tools import execute_tool
from ..observability.logger import AuditLogger
from ..s2s import (
    AssistantTranscript,
    AudioDeltaOut,
    AudioFrameIn,
    CancelResponse,
    CommitTurn,
    EngineError,
    S2SEngine,
    SessionReady,
    SpeechStarted,
    SpeechStopped,
    ToolCallRequested,
    ToolResultIn,
    TruncateItem,
    TurnCompleted,
    UserTranscript,
    create_engine,
)
from .barge_in import PlaybackTracker
from .guardrails import SessionWatchdog

logger = logging.getLogger(__name__)


class CallState(Enum):
    CONNECTING = auto()
    IDLE = auto()
    LISTENING = auto()
    TOOL_RUNNING = auto()
    SPEAKING = auto()
    ESCALATED = auto()
    ENDED = auto()


# Type alias for the coroutine used to push audio to the caller
SendAudioCb = Callable[[bytes], Coroutine]
SendJsonCb = Callable[[dict], Coroutine]


class CallSession:
    def __init__(
        self,
        call_id: str,
        send_audio: SendAudioCb,
        send_json: SendJsonCb,
    ) -> None:
        self.call_id = call_id
        self._send_audio = send_audio
        self._send_json = send_json

        self._settings = get_settings()
        self._engine: S2SEngine = create_engine()
        self._state = CallState.CONNECTING
        self._audit = AuditLogger(call_id=call_id)

        # Server-side auth state — never trusts the model's claim
        self._verified_orders: set[str] = set()

        # Per-turn tracking
        self._current_turn_id: str = ""
        self._turn_start_time: float = 0.0
        self._user_transcript_buf: str = ""
        self._assistant_transcript_buf: str = ""
        self._active_tool_calls: dict[str, float] = {}   # call_id → start_time
        self._active_response_id: Optional[str] = None
        self._unresolved_turns: int = 0

        self._playback = PlaybackTracker(
            suppress_barge_in_ms=self._settings.barge_in_suppress_ms
        )
        self._watchdog: Optional[SessionWatchdog] = None
        self._event_task: Optional[asyncio.Task] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Connect to the S2S engine and begin processing events."""
        logger.info("call_start call_id=%s provider=%s",
                    self.call_id, self._settings.s2s_provider.value)
        await self._engine.connect()
        self._event_task = asyncio.create_task(self._event_loop(), name=f"events_{self.call_id}")
        self._start_watchdog()

    async def end(self, reason: str = "normal") -> None:
        """Cleanly terminate the call."""
        if self._state == CallState.ENDED:
            return
        self._state = CallState.ENDED
        logger.info("call_end call_id=%s reason=%s", self.call_id, reason)
        if self._watchdog:
            self._watchdog.stop()
        if self._event_task:
            self._event_task.cancel()
        await self._engine.disconnect()
        await self._audit.flush()
        await self._send_json({"type": "call_ended", "reason": reason})

    # ── Inbound audio from caller ─────────────────────────────────────────────

    async def receive_audio(self, data: bytes) -> None:
        """Called by the gateway for every audio chunk received from the caller."""
        if self._state == CallState.ENDED:
            return
        if self._watchdog:
            self._watchdog.mark_activity()
        await self._engine.send(AudioFrameIn(data=data))

    # ── Outbound event loop ───────────────────────────────────────────────────

    async def _event_loop(self) -> None:
        """Main coroutine — consume normalized events from the S2S engine."""
        try:
            async for event in self._engine.events():
                await self._handle_event(event)
                if self._state == CallState.ENDED:
                    break
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("event_loop_crash call_id=%s", self.call_id)
            await self.end("error")

    async def _handle_event(self, event: Any) -> None:  # noqa: C901
        if isinstance(event, SessionReady):
            self._state = CallState.IDLE
            logger.info("session_ready session_id=%s", event.session_id)
            await self._send_json({"type": "session_ready", "session_id": event.session_id})

        elif isinstance(event, SpeechStarted):
            if self._state == CallState.SPEAKING and self._playback.barge_in_allowed():
                await self._handle_barge_in(event)
            self._state = CallState.LISTENING
            self._start_turn()
            if self._watchdog:
                self._watchdog.mark_activity()
            await self._send_json({"type": "speech_started"})

        elif isinstance(event, SpeechStopped):
            await self._send_json({"type": "speech_stopped"})

        elif isinstance(event, AudioDeltaOut):
            if self._state == CallState.ENDED:
                return
            if self._active_response_id != event.response_id:
                self._active_response_id = event.response_id
                self._playback.start_response(event.item_id, event.response_id)
                self._state = CallState.SPEAKING

            chunk_ms = self._bytes_to_ms(len(event.data))
            self._playback.mark_audio_sent(chunk_ms)
            await self._send_audio(event.data)

        elif isinstance(event, UserTranscript):
            if event.is_final:
                self._user_transcript_buf = event.text
                logger.debug("user_transcript call_id=%s text=%r", self.call_id, event.text[:80])
            await self._send_json({"type": "user_transcript", "text": event.text, "final": event.is_final})

        elif isinstance(event, AssistantTranscript):
            self._assistant_transcript_buf += event.text if not event.is_final else ""
            if event.is_final:
                self._assistant_transcript_buf = event.text
            await self._send_json({
                "type": "assistant_transcript",
                "text": event.text,
                "final": event.is_final,
            })

        elif isinstance(event, ToolCallRequested):
            self._state = CallState.TOOL_RUNNING
            self._active_tool_calls[event.call_id] = time.monotonic()
            await self._send_json({
                "type": "tool_call_started",
                "tool": event.tool_name,
                "call_id": event.call_id,
            })
            asyncio.create_task(self._run_tool(event))

        elif isinstance(event, TurnCompleted):
            self._state = CallState.IDLE
            self._playback.reset()
            self._active_response_id = None
            await self._finish_turn(event)
            await self._send_json({
                "type": "turn_completed",
                "response_id": event.response_id,
                "cost_usd": event.estimated_cost_usd,
            })

        elif isinstance(event, EngineError):
            logger.error("engine_error code=%s msg=%s fatal=%s",
                         event.code, event.message, event.is_fatal)
            await self._send_json({"type": "engine_error", "code": event.code, "message": event.message})
            if event.is_fatal:
                await self.end("engine_fatal_error")

    # ── Barge-in ──────────────────────────────────────────────────────────────

    async def _handle_barge_in(self, event: SpeechStarted) -> None:
        offset_ms = self._playback.get_playback_offset_ms()
        item_id = self._playback.current_item_id
        logger.info("barge_in call_id=%s item_id=%s offset_ms=%d", self.call_id, item_id, offset_ms)

        # Cancel the current response
        await self._engine.send(CancelResponse(playback_offset_ms=offset_ms))

        # Truncate the conversation history at the exact offset the caller heard
        if item_id:
            await self._engine.send(TruncateItem(item_id=item_id, audio_end_ms=offset_ms))

        self._playback.reset()
        await self._send_json({"type": "barge_in", "offset_ms": offset_ms})

    # ── Tool execution ────────────────────────────────────────────────────────

    async def _run_tool(self, req: ToolCallRequested) -> None:
        try:
            result = await asyncio.wait_for(
                execute_tool(
                    req.tool_name,
                    req.arguments,
                    session_verified_orders=self._verified_orders,
                ),
                timeout=self._settings.tool_timeout_s,
            )
        except asyncio.TimeoutError:
            result = {
                "error": True,
                "message": "I'm sorry, that's taking longer than expected. Let me try again or connect you to a human agent.",
            }
        except Exception as exc:
            logger.exception("tool_exec_error tool=%s", req.tool_name)
            result = {"error": True, "message": "An internal error occurred."}

        # Discard result if call ended while tool was running
        if self._state == CallState.ENDED:
            return

        # Discard if a barge-in has superseded this turn
        if req.call_id not in self._active_tool_calls:
            logger.info("tool_discarded_stale call_id=%s tool=%s", self.call_id, req.tool_name)
            return

        latency_ms = int((time.monotonic() - self._active_tool_calls.pop(req.call_id)) * 1000)
        await self._send_json({
            "type": "tool_call_done",
            "tool": req.tool_name,
            "call_id": req.call_id,
            "latency_ms": latency_ms,
            "success": not result.get("error"),
        })

        # Async compliance monitor — check for escalation signals
        if req.tool_name == "escalate_to_human" and result.get("success"):
            await self._send_json({"type": "escalation", "ticket": result.get("ticket_id")})
            self._state = CallState.ESCALATED

        await self._engine.send(ToolResultIn(
            call_id=req.call_id,
            tool_name=req.tool_name,
            result=result,
        ))

    # ── Turn bookkeeping ──────────────────────────────────────────────────────

    def _start_turn(self) -> None:
        self._current_turn_id = uuid.uuid4().hex[:8]
        self._turn_start_time = time.monotonic()
        self._user_transcript_buf = ""
        self._assistant_transcript_buf = ""

    async def _finish_turn(self, completed: TurnCompleted) -> None:
        from ..observability.logger import TurnRecord
        from .guardrails import redact_pii

        total_ms = int((time.monotonic() - self._turn_start_time) * 1000) if self._turn_start_time else 0

        record = TurnRecord(
            call_id=self.call_id,
            turn_id=self._current_turn_id,
            provider=self._settings.s2s_provider.value,
            user_transcript=redact_pii(self._user_transcript_buf),
            assistant_transcript=redact_pii(self._assistant_transcript_buf),
            turn_total_ms=total_ms,
            input_audio_tokens=completed.input_audio_tokens,
            output_audio_tokens=completed.output_audio_tokens,
            estimated_cost_usd=completed.estimated_cost_usd,
        )
        await self._audit.write_turn(record)

    # ── Watchdog callbacks ────────────────────────────────────────────────────

    def _start_watchdog(self) -> None:
        s = self._settings
        self._watchdog = SessionWatchdog(
            max_call_duration_s=s.max_call_duration_s,
            idle_nudge_after_s=s.idle_nudge_after_s,
            max_idle_nudges=s.max_idle_nudges,
            session_expiry_warning_s=max(s.max_call_duration_s - 60, 60),
            on_idle_nudge=self._on_idle_nudge,
            on_max_duration=self._on_max_duration,
            on_expiry_warning=self._on_expiry_warning,
        )
        self._watchdog.start()

    async def _on_idle_nudge(self) -> None:
        if self._watchdog and self._watchdog._nudge_count >= self._settings.max_idle_nudges:
            text = IDLE_NUDGE_FINAL_TEXT
        else:
            text = IDLE_NUDGE_TEXT
        await self._send_json({"type": "nudge", "text": text})
        # Inject a text message so the S2S model speaks the nudge
        # (direct injection via engine not shown; real impl sends conversation.item.create)

    async def _on_max_duration(self) -> None:
        await self._send_json({"type": "max_duration_reached"})
        await self.end("max_duration")

    async def _on_expiry_warning(self) -> None:
        await self._send_json({"type": "expiry_warning", "text": SESSION_EXPIRY_WARNING_TEXT})

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _bytes_to_ms(self, byte_count: int) -> int:
        """Convert PCM16 byte count to milliseconds at the configured sample rate."""
        # PCM16 = 2 bytes per sample, mono
        samples = byte_count // 2
        return int(samples * 1000 / self._settings.audio_sample_rate_web)
