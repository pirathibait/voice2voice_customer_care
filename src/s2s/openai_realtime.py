"""
Shared adapter for Azure OpenAI Realtime and OpenAI Realtime APIs.
Both use the identical WebSocket event protocol; only the URL and auth header differ.

Wire protocol reference:
  https://platform.openai.com/docs/guides/realtime-websocket
  https://learn.microsoft.com/azure/ai-services/openai/realtime-audio-reference
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, AsyncIterator, Optional

import websockets
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from ..config import S2SProvider, get_settings
from ..domain.prompts import GREETING_TEXT, SYSTEM_PROMPT
from ..domain.tools import TOOL_SCHEMAS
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

# Cost estimates per 1M tokens (update from vendor pricing page)
_COST_INPUT_PER_M = 0.10    # USD — audio input tokens
_COST_OUTPUT_PER_M = 0.20   # USD — audio output tokens


class OpenAIRealtimeEngine(S2SEngine):
    """
    Adapter for both OpenAI Realtime and Azure OpenAI Realtime.
    Configured by settings.s2s_provider (S2SProvider.OPENAI or S2SProvider.AZURE).
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._ws: Optional[Any] = None
        self._event_queue: asyncio.Queue[S2SEvent] = asyncio.Queue()
        self._recv_task: Optional[asyncio.Task] = None
        self._pending_tool_calls: dict[str, ToolCallRequested] = {}

    # ── Connection ────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        s = self._settings
        url = s.realtime_url
        headers = self._build_headers()

        logger.info("s2s_connect provider=%s url=%s", s.s2s_provider.value, url)
        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=10,
            max_size=10 * 1024 * 1024,  # 10 MB
        )
        self._recv_task = asyncio.create_task(self._receive_loop(), name="s2s_recv")
        await self._initialize_session()
        logger.info("s2s_connected")

    def _build_headers(self) -> dict[str, str]:
        s = self._settings
        if s.s2s_provider == S2SProvider.AZURE:
            return {
                "api-key": s.azure_openai_api_key or "",
                "OpenAI-Beta": "realtime=v1",
            }
        return {
            "Authorization": f"Bearer {s.openai_api_key or ''}",
            "OpenAI-Beta": "realtime=v1",
        }

    async def _initialize_session(self) -> None:
        s = self._settings
        payload: dict[str, Any] = {
            "type": "session.update",
            "session": {
                "modalities": ["audio", "text"],
                "instructions": SYSTEM_PROMPT,
                "voice": s.agent_voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": self._vad_config(),
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "max_response_output_tokens": s.max_tokens_per_turn,
            },
        }
        await self._ws_send(payload)

        # Trigger the opening greeting
        await self._ws_send({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Start the call with the greeting."}],
            },
        })
        await self._ws_send({"type": "response.create"})

    def _vad_config(self) -> dict[str, Any]:
        s = self._settings
        if s.vad_mode == "semantic":
            return {
                "type": "semantic_vad",
                "eagerness": "medium",
            }
        return {
            "type": "server_vad",
            "threshold": s.vad_threshold,
            "prefix_padding_ms": s.vad_prefix_padding_ms,
            "silence_duration_ms": s.vad_silence_ms,
            "create_response": True,
        }

    async def disconnect(self) -> None:
        if self._recv_task:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ws:
            await self._ws.close()
            self._ws = None
        logger.info("s2s_disconnected")

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    # ── Sending ───────────────────────────────────────────────────────────────

    async def send(self, command: S2SCommand) -> None:
        if isinstance(command, AudioFrameIn):
            encoded = base64.b64encode(command.data).decode()
            await self._ws_send({"type": "input_audio_buffer.append", "audio": encoded})

        elif isinstance(command, CommitTurn):
            await self._ws_send({"type": "input_audio_buffer.commit"})
            await self._ws_send({"type": "response.create"})

        elif isinstance(command, CancelResponse):
            await self._ws_send({"type": "response.cancel"})

        elif isinstance(command, TruncateItem):
            await self._ws_send({
                "type": "conversation.item.truncate",
                "item_id": command.item_id,
                "content_index": 0,
                "audio_end_ms": command.audio_end_ms,
            })

        elif isinstance(command, ToolResultIn):
            # Remove internal latency key before sending to provider
            result = {k: v for k, v in command.result.items() if not k.startswith("_")}
            await self._ws_send({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": command.call_id,
                    "output": json.dumps(result),
                },
            })
            await self._ws_send({"type": "response.create"})

    async def _ws_send(self, payload: dict) -> None:
        if not self._ws:
            raise RuntimeError("S2S WebSocket not connected")
        await self._ws.send(json.dumps(payload))

    # ── Receiving ─────────────────────────────────────────────────────────────

    async def _receive_loop(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                    event = self._parse_event(msg)
                    if event is not None:
                        await self._event_queue.put(event)
                except Exception as exc:
                    logger.warning("s2s_parse_error msg_type=%s err=%s",
                                   raw[:60] if isinstance(raw, str) else "?", exc)
        except (ConnectionClosedOK, ConnectionClosedError) as exc:
            logger.info("s2s_ws_closed code=%s", exc.code if hasattr(exc, "code") else "?")
            await self._event_queue.put(EngineError(code="ws_closed", message=str(exc), is_fatal=True))
        except asyncio.CancelledError:
            pass

    def _parse_event(self, msg: dict) -> Optional[S2SEvent]:  # noqa: C901
        t = msg.get("type", "")

        if t == "session.created":
            return SessionReady(session_id=msg.get("session", {}).get("id", ""))

        if t == "input_audio_buffer.speech_started":
            return SpeechStarted(item_id=msg.get("item_id"))

        if t == "input_audio_buffer.speech_stopped":
            return SpeechStopped(item_id=msg.get("item_id"))

        if t == "response.audio.delta":
            raw = msg.get("delta", "")
            return AudioDeltaOut(
                data=base64.b64decode(raw),
                item_id=msg.get("item_id", ""),
                response_id=msg.get("response_id", ""),
            )

        if t == "conversation.item.input_audio_transcription.completed":
            return UserTranscript(
                text=msg.get("transcript", ""),
                item_id=msg.get("item_id", ""),
                is_final=True,
            )

        if t == "response.audio_transcript.delta":
            return AssistantTranscript(
                text=msg.get("delta", ""),
                item_id=msg.get("item_id", ""),
                is_final=False,
            )

        if t == "response.audio_transcript.done":
            return AssistantTranscript(
                text=msg.get("transcript", ""),
                item_id=msg.get("item_id", ""),
                is_final=True,
            )

        if t == "response.function_call_arguments.done":
            call_id = msg.get("call_id", "")
            tool_name = msg.get("name", "")
            try:
                arguments = json.loads(msg.get("arguments", "{}"))
            except json.JSONDecodeError:
                arguments = {}
            tc = ToolCallRequested(
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
                item_id=msg.get("item_id", ""),
            )
            self._pending_tool_calls[call_id] = tc
            return tc

        if t == "response.done":
            usage = msg.get("response", {}).get("usage", {})
            input_audio = usage.get("input_token_details", {}).get("audio_tokens", 0)
            output_audio = usage.get("output_token_details", {}).get("audio_tokens", 0)
            input_text = usage.get("input_token_details", {}).get("text_tokens", 0)
            output_text = usage.get("output_token_details", {}).get("text_tokens", 0)
            cost = (
                (input_audio / 1_000_000) * _COST_INPUT_PER_M
                + (output_audio / 1_000_000) * _COST_OUTPUT_PER_M
            )
            return TurnCompleted(
                response_id=msg.get("response", {}).get("id", ""),
                input_audio_tokens=input_audio,
                output_audio_tokens=output_audio,
                input_text_tokens=input_text,
                output_text_tokens=output_text,
                estimated_cost_usd=round(cost, 6),
            )

        if t == "error":
            err = msg.get("error", {})
            return EngineError(
                code=err.get("code", "unknown"),
                message=err.get("message", ""),
                is_fatal=err.get("code") in {"server_error", "rate_limit_exceeded"},
            )

        return None   # Silently ignore unrecognised events

    async def events(self) -> AsyncIterator[S2SEvent]:  # type: ignore[override]
        while True:
            yield await self._event_queue.get()
