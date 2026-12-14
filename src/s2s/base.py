"""
Normalized internal S2S event types and abstract engine interface.

Every S2S provider adapter translates vendor-specific wire messages into
these clean events so the orchestration layer never imports provider code.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Optional


# ── Inbound commands (Gateway → S2S Engine) ───────────────────────────────────

@dataclass
class AudioFrameIn:
    """Raw audio bytes to append to the input buffer."""
    data: bytes
    sample_rate: int = 24000      # 24000 for web; 8000 for phone
    encoding: str = "pcm16"       # "pcm16" or "g711_ulaw"


@dataclass
class CommitTurn:
    """Signal that the caller's turn is complete (manual VAD mode)."""


@dataclass
class CancelResponse:
    """Interrupt the current bot response (barge-in)."""
    playback_offset_ms: int = 0   # ms of bot audio actually heard by caller


@dataclass
class TruncateItem:
    """Truncate a specific conversation item at an exact audio offset."""
    item_id: str
    audio_end_ms: int


@dataclass
class ToolResultIn:
    """Return a tool execution result to the S2S model."""
    call_id: str
    tool_name: str
    result: dict[str, Any]


# ── Outbound events (S2S Engine → Gateway) ───────────────────────────────────

@dataclass
class SpeechStarted:
    """VAD detected the caller started speaking (barge-in signal)."""
    item_id: Optional[str] = None


@dataclass
class SpeechStopped:
    """VAD detected end of caller's speech turn."""
    item_id: Optional[str] = None


@dataclass
class AudioDeltaOut:
    """A chunk of bot audio to stream to the caller."""
    data: bytes
    item_id: str
    response_id: str


@dataclass
class UserTranscript:
    """Incremental or final transcript of what the caller said."""
    text: str
    item_id: str
    is_final: bool = False


@dataclass
class AssistantTranscript:
    """Incremental or final transcript of what the bot said."""
    text: str
    item_id: str
    is_final: bool = False


@dataclass
class ToolCallRequested:
    """The model wants to call a tool."""
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    item_id: str


@dataclass
class TurnCompleted:
    """The bot's response turn finished."""
    response_id: str
    input_audio_tokens: int = 0
    output_audio_tokens: int = 0
    input_text_tokens: int = 0
    output_text_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class SessionReady:
    """Engine connected and session initialized."""
    session_id: str


@dataclass
class EngineError:
    """Non-fatal error from the S2S provider."""
    code: str
    message: str
    is_fatal: bool = False


# Union type alias for type-checkers
S2SEvent = (
    SpeechStarted
    | SpeechStopped
    | AudioDeltaOut
    | UserTranscript
    | AssistantTranscript
    | ToolCallRequested
    | TurnCompleted
    | SessionReady
    | EngineError
)

S2SCommand = (
    AudioFrameIn
    | CommitTurn
    | CancelResponse
    | TruncateItem
    | ToolResultIn
)


# ── Abstract Engine Interface ─────────────────────────────────────────────────

class S2SEngine(abc.ABC):
    """
    Pluggable adapter interface.
    Implementations: OpenAIRealtimeEngine, GeminiLiveEngine, LocalGPUEngine, MockEngine.
    """

    @abc.abstractmethod
    async def connect(self) -> None:
        """Open upstream connection and perform session initialization."""

    @abc.abstractmethod
    async def disconnect(self) -> None:
        """Cleanly close the upstream connection."""

    @abc.abstractmethod
    async def send(self, command: S2SCommand) -> None:
        """Send a command to the S2S provider."""

    @abc.abstractmethod
    def events(self) -> AsyncIterator[S2SEvent]:
        """
        Async iterator that yields normalized S2SEvents as they arrive
        from the upstream provider.
        """

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """True if the upstream WebSocket is open."""
