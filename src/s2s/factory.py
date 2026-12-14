"""Engine factory — returns the correct S2SEngine based on settings."""

from __future__ import annotations

from ..config import S2SProvider, get_settings
from .base import S2SEngine


def create_engine() -> S2SEngine:
    provider = get_settings().s2s_provider

    if provider in (S2SProvider.AZURE, S2SProvider.OPENAI):
        from .openai_realtime import OpenAIRealtimeEngine
        return OpenAIRealtimeEngine()

    if provider == S2SProvider.GEMINI:
        from .gemini_live import GeminiLiveEngine
        return GeminiLiveEngine()

    if provider == S2SProvider.LOCAL_GPU:
        from .local_gpu import LocalGPUEngine
        return LocalGPUEngine()

    if provider == S2SProvider.OLLAMA:
        from .ollama_engine import OllamaEngine
        return OllamaEngine()

    # Default / fallback
    from .mock_engine import MockS2SEngine
    return MockS2SEngine()
