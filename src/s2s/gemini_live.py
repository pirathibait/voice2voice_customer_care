"""
Google Gemini Live API adapter (Vertex AI / AI Studio).

Wire protocol: bidirectional WebSocket with JSON-framed messages.
Reference: https://ai.google.dev/api/multimodal-live

NOTE: Gemini Live uses a different event schema than OpenAI Realtime.
      This adapter normalizes it to the same S2SEvent types.
      Audio format: PCM16 16 kHz input / 24 kHz output.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, AsyncIterator, Optional

import websockets

from ..config import get_settings
from ..domain.prompts import SYSTEM_PROMPT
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

_GEMINI_WS_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"


def _openai_tool_to_gemini(tool: dict) -> dict:
    """Convert OpenAI Realtime tool schema to Gemini function declaration format."""
    fn = tool.get("function", tool)   # handle both wrapped and bare formats
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {}),
    }


class GeminiLiveEngine(S2SEngine):
    """
    Adapter for Google Gemini Live API (bidirectional streaming).
    Set S2S_PROVIDER=gemini and GOOGLE_API_KEY in .env to activate.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._ws: Optional[Any] = None
        self._queue: asyncio.Queue[S2SEvent] = asyncio.Queue()
        self._recv_task: Optional[asyncio.Task] = None
        self._session_id: str = ""

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    async def connect(self) -> None:
        s = self._settings
        api_key = s.google_api_key
        url = f"{_GEMINI_WS_URL}?key={api_key}"

        logger.info("gemini_connect model=%s", s.gemini_model)
        self._ws = await websockets.connect(url, max_size=10 * 1024 * 1024)
        self._recv_task = asyncio.create_task(self._receive_loop(), name="gemini_recv")
        await self._send_setup()

    async def _send_setup(self) -> None:
        s = self._settings
        gemini_tools = [_openai_tool_to_gemini(t) for t in TOOL_SCHEMAS]
        setup = {
            "setup": {
                "model": f"models/{s.gemini_model}",
                "generation_config": {
                    "response_modalities": ["AUDIO"],
                    "speech_config": {
                        "voice_config": {"prebuilt_voice_config": {"voice_name": "Aoede"}},
                    },
                },
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "tools": [{"function_declarations": gemini_tools}],
            }
        }
        await self._ws.send(json.dumps(setup))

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

    async def send(self, command: S2SCommand) -> None:
        if isinstance(command, AudioFrameIn):
            encoded = base64.b64encode(command.data).decode()
            msg = {
                "realtimeInput": {
                    "mediaChunks": [{"mimeType": "audio/pcm;rate=16000", "data": encoded}]
                }
            }
            await self._ws.send(json.dumps(msg))

        elif isinstance(command, CommitTurn):
            # Gemini uses activity signals
            await self._ws.send(json.dumps({"clientContent": {"turnComplete": True}}))

        elif isinstance(command, CancelResponse):
            # Gemini does not have a direct cancel; ignore (VAD handles it)
            pass

        elif isinstance(command, TruncateItem):
            pass   # Not supported in Gemini Live

        elif isinstance(command, ToolResultIn):
            result_clean = {k: v for k, v in command.result.items() if not k.startswith("_")}
            msg = {
                "toolResponse": {
                    "functionResponses": [{
                        "id": command.call_id,
                        "name": command.tool_name,
                        "response": {"output": result_clean},
                    }]
                }
            }
            await self._ws.send(json.dumps(msg))

    async def _receive_loop(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                    events = self._parse_message(msg)
                    for ev in events:
                        await self._queue.put(ev)
                except Exception as exc:
                    logger.warning("gemini_parse_error: %s", exc)
        except Exception as exc:
            await self._queue.put(EngineError(code="ws_closed", message=str(exc), is_fatal=True))

    def _parse_message(self, msg: dict) -> list[S2SEvent]:
        events: list[S2SEvent] = []

        if "setupComplete" in msg:
            import uuid as _uuid
            self._session_id = _uuid.uuid4().hex
            events.append(SessionReady(session_id=self._session_id))
            return events

        sc = msg.get("serverContent", {})

        if sc.get("interrupted"):
            events.append(SpeechStarted())

        for part in sc.get("modelTurn", {}).get("parts", []):
            if "inlineData" in part:
                data = base64.b64decode(part["inlineData"]["data"])
                events.append(AudioDeltaOut(data=data, item_id="", response_id=""))
            if "text" in part:
                events.append(AssistantTranscript(text=part["text"], item_id="", is_final=False))

        if sc.get("turnComplete"):
            events.append(TurnCompleted(response_id=""))

        for fc in msg.get("toolCall", {}).get("functionCalls", []):
            events.append(ToolCallRequested(
                call_id=fc.get("id", ""),
                tool_name=fc.get("name", ""),
                arguments=fc.get("args", {}),
                item_id="",
            ))

        return events

    async def events(self) -> AsyncIterator[S2SEvent]:  # type: ignore[override]
        while True:
            yield await self._queue.get()
