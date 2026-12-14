"""
Pydantic settings — single source of truth for all environment configuration.
Supports four S2S provider presets: azure, openai, gemini, local-gpu, mock.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class S2SProvider(str, Enum):
    AZURE = "azure"
    OPENAI = "openai"
    GEMINI = "gemini"
    LOCAL_GPU = "local-gpu"
    OLLAMA = "ollama"
    MOCK = "mock"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "S2S E-Commerce Customer Care"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: LogLevel = LogLevel.INFO

    # ── S2S Provider ─────────────────────────────────────────────────────────
    s2s_provider: S2SProvider = S2SProvider.MOCK

    # Azure OpenAI Realtime
    azure_openai_api_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None          # e.g. https://<resource>.openai.azure.com
    azure_openai_deployment: str = "gpt-4o-realtime-preview"
    azure_openai_api_version: str = "2025-04-01-preview"

    # OpenAI Realtime (direct)
    openai_api_key: Optional[str] = None
    openai_realtime_model: str = "gpt-4o-realtime-preview-2024-12-17"

    # Google Gemini Live
    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.0-flash-live-001"

    # Local GPU (Ultravox / Qwen2.5-Omni via vLLM)
    local_s2s_url: str = "ws://localhost:8001/ws/s2s"

    # ── Ollama (local cascaded STT → LLM → TTS) ──────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"          # any tool-calling model in your Ollama
    ollama_stt_model: str = "whisper"          # faster-whisper model size: tiny/base/small/medium
    ollama_tts_backend: str = "pyttsx3"        # pyttsx3 | kokoro | edge-tts
    ollama_tts_voice: str = "en-IN"            # pyttsx3 voice string or Kokoro voice ID
    ollama_vad_silence_ms: int = 800           # ms of silence before treating turn as complete

    # ── Audio ────────────────────────────────────────────────────────────────
    audio_sample_rate_web: int = 24000        # PCM16, browser
    audio_sample_rate_phone: int = 8000       # G.711 µ-law, telephony
    audio_channels: int = 1
    audio_chunk_ms: int = 100                 # ms per outbound audio packet

    # ── VAD ──────────────────────────────────────────────────────────────────
    vad_mode: Literal["semantic", "server_vad"] = "semantic"
    vad_silence_ms: int = 500                 # used only with server_vad
    vad_prefix_padding_ms: int = 300
    vad_threshold: float = 0.5

    # ── Session & Guardrails ─────────────────────────────────────────────────
    max_call_duration_s: int = 600            # 10 minutes hard limit
    idle_nudge_after_s: int = 15              # prompt caller after silence
    max_idle_nudges: int = 2                  # disconnect after 2 unanswered nudges
    max_tokens_per_turn: int = 300            # keep replies concise (~25-35 words)
    barge_in_suppress_ms: int = 200           # suppress barge-in during initial playback ramp

    # ── Tool Timeouts ────────────────────────────────────────────────────────
    tool_timeout_s: float = 5.0
    tool_retry_attempts: int = 2

    # ── State Store ──────────────────────────────────────────────────────────
    redis_url: Optional[str] = None           # None → in-memory (POC)
    session_ttl_s: int = 3600

    # ── Observability ────────────────────────────────────────────────────────
    audit_log_path: str = "logs/audit"
    telemetry_enabled: bool = True
    otel_endpoint: Optional[str] = None      # OpenTelemetry OTLP endpoint

    # ── Mock OMS (POC) ───────────────────────────────────────────────────────
    mock_oms_data_path: str = "src/domain/adapters/mock_data.json"

    # ── Persona ──────────────────────────────────────────────────────────────
    agent_voice: str = "alloy"               # TTS voice name (provider-specific)
    agent_language: str = "en-IN"

    @field_validator("azure_openai_api_key", "azure_openai_endpoint", mode="before")
    @classmethod
    def _require_azure_fields(cls, v: Optional[str], info) -> Optional[str]:
        # Lazy validation — enforced at startup in main.py
        return v

    @property
    def realtime_url(self) -> str:
        """Construct the upstream WebSocket URL for the active S2S provider."""
        if self.s2s_provider == S2SProvider.AZURE:
            assert self.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT is required"
            base = self.azure_openai_endpoint.rstrip("/")
            return (
                f"{base}/openai/realtime"
                f"?api-version={self.azure_openai_api_version}"
                f"&deployment={self.azure_openai_deployment}"
            ).replace("https://", "wss://").replace("http://", "ws://")
        if self.s2s_provider == S2SProvider.OPENAI:
            return "wss://api.openai.com/v1/realtime"
        if self.s2s_provider == S2SProvider.LOCAL_GPU:
            return self.local_s2s_url
        return ""  # MOCK / GEMINI handled separately


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
