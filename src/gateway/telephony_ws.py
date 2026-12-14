"""
Telephony WebSocket gateway — Phase 2.

Handles Twilio Media Streams and Azure Communication Services (ACS) Call Automation.
Both deliver 8 kHz G.711 µ-law audio encoded as base64 JSON frames.

Twilio Media Streams format:
  {"event": "connected",  "protocol": "Call", "version": "1.0"}
  {"event": "start",      "streamSid": "...", "start": {...}}
  {"event": "media",      "media": {"payload": "<base64-ulaw>"}}
  {"event": "stop"}

ACS Call Automation uses a similar pattern via WebSocket Audio Streaming.

The handler:
  1. Decodes base64 µ-law → PCM16 8 kHz.
  2. (Optional) resamples to 24 kHz for providers that require it.
  3. Passes frames to CallSession.receive_audio() — identical to web path.
  4. Receives bot audio (PCM16 24 kHz) from CallSession, re-encodes to µ-law,
     and sends back to Twilio / ACS as base64 JSON.
"""

from __future__ import annotations

import base64
import json
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import get_settings
from ..observability.telemetry import get_telemetry
from ..session.call_session import CallSession
from .codecs import pcm16_to_ulaw, resample_pcm16, ulaw_to_pcm16

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/telephony")
async def telephony_ws_handler(ws: WebSocket) -> None:
    """
    Twilio / ACS Media Streams WebSocket endpoint.
    Wire: G.711 µ-law 8 kHz base64 JSON ↔ CallSession PCM16.
    """
    await ws.accept()
    call_id = uuid.uuid4().hex
    settings = get_settings()
    telemetry = get_telemetry()
    telemetry.record_call_start()
    logger.info("telephony_connect call_id=%s", call_id)

    stream_sid: str = ""

    # ── Callbacks ─────────────────────────────────────────────────────────────

    async def send_audio(pcm16_data: bytes) -> None:
        """Re-encode bot audio as G.711 µ-law and send back over Twilio stream."""
        try:
            # Downsample 24 kHz → 8 kHz for telephony
            pcm8k = resample_pcm16(pcm16_data, from_rate=24000, to_rate=8000)
            ulaw = pcm16_to_ulaw(pcm8k)
            payload = base64.b64encode(ulaw).decode()
            msg = {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": payload},
            }
            await ws.send_text(json.dumps(msg))
        except Exception:
            pass

    async def send_json_msg(msg: dict) -> None:
        # Telephony channel: forward control messages as JSON
        try:
            await ws.send_text(json.dumps({"event": "control", "data": msg}))
        except Exception:
            pass

    session = CallSession(call_id=call_id, send_audio=send_audio, send_json=send_json_msg)

    try:
        await session.start()

        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            event = msg.get("event", "")

            if event == "start":
                stream_sid = msg.get("streamSid", "")
                logger.info("telephony_stream_start stream_sid=%s", stream_sid)

            elif event == "media":
                payload = msg.get("media", {}).get("payload", "")
                if payload:
                    ulaw_data = base64.b64decode(payload)
                    pcm8k = ulaw_to_pcm16(ulaw_data)
                    # Upsample 8 kHz → 24 kHz for providers that require PCM16 24 kHz
                    pcm24k = resample_pcm16(pcm8k, from_rate=8000, to_rate=24000)
                    await session.receive_audio(pcm24k)

            elif event == "stop":
                logger.info("telephony_stream_stop call_id=%s", call_id)
                await session.end("telephony_hangup")
                break

            elif event == "connected":
                logger.info("telephony_connected version=%s", msg.get("version"))

    except WebSocketDisconnect:
        logger.info("telephony_disconnect call_id=%s", call_id)
    except Exception:
        logger.exception("telephony_error call_id=%s", call_id)
    finally:
        await session.end("connection_closed")
        telemetry.record_call_end(0, 0, 0)
