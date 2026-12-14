"""
Local GPU S2S adapter — connects to a self-hosted inference server
(e.g., Ultravox or Qwen2.5-Omni served via vLLM or a custom WebSocket server)
behind the same S2SEngine interface.

The local server is expected to accept the same OpenAI Realtime-compatible
WebSocket protocol. If your local model server uses a different protocol,
adapt _parse_event() and send() accordingly.

Hardware requirement: NVIDIA GPU with ≥ 16 GB VRAM (RTX 4090 / A10G / L4).
"""

from __future__ import annotations

import logging

from ..config import get_settings
from .openai_realtime import OpenAIRealtimeEngine

logger = logging.getLogger(__name__)


class LocalGPUEngine(OpenAIRealtimeEngine):
    """
    Thin subclass that overrides _build_headers() and uses local_s2s_url.
    If your local server implements the OpenAI Realtime wire protocol, no
    further changes are needed. Otherwise override _initialize_session() and
    _parse_event() for the specific local server protocol.
    """

    def _build_headers(self) -> dict[str, str]:
        # Local server typically needs no auth — add a bearer token if needed
        return {}

    async def connect(self) -> None:
        # Patch realtime_url to point at the local GPU server
        import websockets
        s = self._settings
        url = s.local_s2s_url
        logger.info("local_gpu_connect url=%s", url)

        self._ws = await websockets.connect(
            url,
            additional_headers=self._build_headers(),
            ping_interval=20,
            ping_timeout=10,
            max_size=10 * 1024 * 1024,
        )
        import asyncio
        self._recv_task = asyncio.create_task(self._receive_loop(), name="local_gpu_recv")
        await self._initialize_session()
        logger.info("local_gpu_connected")
