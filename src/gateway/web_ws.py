"""
Browser WebSocket gateway handler.

Endpoint: ws[s]://<host>/ws/call

Protocol (all messages are JSON except binary audio frames):
  Client → Server:
    Binary frame  → raw PCM16 24 kHz mono audio bytes
    {"type": "ping"}
    {"type": "end_call"}

  Server → Client:
    Binary frame  → raw PCM16 24 kHz mono audio bytes (bot speech)
    {"type": "session_ready",    "session_id": "..."}
    {"type": "speech_started"}
    {"type": "speech_stopped"}
    {"type": "user_transcript",  "text": "...", "final": true|false}
    {"type": "assistant_transcript", "text": "...", "final": true|false}
    {"type": "tool_call_started","tool": "...", "call_id": "..."}
    {"type": "tool_call_done",   "tool": "...", "call_id": "...", "latency_ms": N, "success": bool}
    {"type": "turn_completed",   "response_id": "...", "cost_usd": N}
    {"type": "barge_in",         "offset_ms": N}
    {"type": "nudge",            "text": "..."}
    {"type": "escalation",       "ticket": "..."}
    {"type": "engine_error",     "code": "...", "message": "..."}
    {"type": "call_ended",       "reason": "..."}
    {"type": "pong"}
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import get_settings
from ..observability.telemetry import get_telemetry
from ..session.call_session import CallSession
from .codecs import validate_pcm16_frame

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/call")
async def websocket_call_handler(ws: WebSocket) -> None:
    """
    Single-call WebSocket handler.
    Each connection creates one isolated CallSession.
    """
    await ws.accept()
    call_id = uuid.uuid4().hex
    settings = get_settings()
    telemetry = get_telemetry()
    telemetry.record_call_start()
    logger.info("ws_connect call_id=%s client=%s", call_id, ws.client)

    # ── Callbacks used by CallSession to push data to the browser ────────────

    async def send_audio(data: bytes) -> None:
        try:
            await ws.send_bytes(data)
        except Exception:
            pass   # connection may have dropped; session end handles it

    async def send_json_msg(msg: dict) -> None:
        try:
            await ws.send_json(msg)
        except Exception:
            pass

    session = CallSession(
        call_id=call_id,
        send_audio=send_audio,
        send_json=send_json_msg,
    )

    try:
        await session.start()

        while True:
            message = await ws.receive()

            if "bytes" in message and message["bytes"]:
                frame = message["bytes"]
                if validate_pcm16_frame(frame):
                    await session.receive_audio(frame)
                else:
                    logger.debug("invalid_frame call_id=%s len=%d", call_id, len(frame))

            elif "text" in message and message["text"]:
                try:
                    data: dict = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")
                if msg_type == "end_call":
                    await session.end("caller_hung_up")
                    break
                elif msg_type == "ping":
                    await ws.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info("ws_disconnect call_id=%s", call_id)
    except Exception:
        logger.exception("ws_error call_id=%s", call_id)
    finally:
        await session.end("connection_closed")
        telemetry.record_call_end(0, 0, 0)
        logger.info("ws_closed call_id=%s", call_id)
