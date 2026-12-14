"""
Ollama Cascaded Voice Engine  (S2S_PROVIDER=ollama)
====================================================

Architecture:
  Browser PCM16 audio
        │
        ▼
  [VAD — silence detection on accumulated frames]
        │  caller turn complete
        ▼
  [STT — faster-whisper  (runs in thread pool)]
        │  transcript text
        ▼
  [Ollama LLM — /api/chat with tool calling  (streaming NDJSON)]
        │  text response + optional tool calls
        ▼
  [Tool dispatcher — same execute_tool() as all other engines]
        │  tool JSON → model continues
        ▼
  [TTS — pyttsx3 (zero deps) | edge-tts (MS Azure voices) | kokoro (high quality)]
        │  PCM16 audio bytes
        ▼
  AudioDeltaOut events → gateway → browser speaker

This is a **cascaded** pipeline, not native S2S.  It adds ~300-600 ms of
STT + TTS overhead compared to a native S2S model, but requires ZERO cloud
API keys and works on any machine that can run Ollama.

Required pip installs (see requirements-ollama.txt):
  faster-whisper        # STT
  httpx                 # already in requirements.txt
  pyttsx3               # TTS (zero-dependency, Windows COM voice)

Optional better TTS:
  edge-tts              # pip install edge-tts   (uses MS Edge TTS, free, no key)
  kokoro-onnx           # pip install kokoro-onnx (high quality, CPU-friendly)
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import struct
import time
import uuid
import wave
from typing import Any, AsyncIterator, Optional

import httpx

from ..config import get_settings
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
    ToolResultIn,
    TruncateItem,
    TurnCompleted,
    UserTranscript,
)

logger = logging.getLogger(__name__)

# ── Tool schema conversion: OpenAI → Ollama format ───────────────────────────

def _to_ollama_tool(schema: dict) -> dict:
    """Convert OpenAI Realtime tool schema to Ollama /api/chat tool format."""
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema.get("description", ""),
            "parameters": schema.get("parameters", {}),
        },
    }


OLLAMA_TOOLS = [_to_ollama_tool(t) for t in TOOL_SCHEMAS]

# ── PCM16 helpers ─────────────────────────────────────────────────────────────

def _pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap raw PCM16 mono bytes in a WAV container for Whisper."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def _rms_energy(pcm16: bytes) -> float:
    """Return RMS energy of a PCM16 buffer (0.0 – 32768.0)."""
    if len(pcm16) < 2:
        return 0.0
    samples = struct.unpack(f"<{len(pcm16)//2}h", pcm16)
    return (sum(s * s for s in samples) / len(samples)) ** 0.5


# ── STT: faster-whisper ───────────────────────────────────────────────────────

def _transcribe_wav(wav_bytes: bytes, model_size: str = "base") -> str:
    """
    Transcribe audio synchronously using faster-whisper.
    Runs in a thread pool — never blocks the event loop.
    """
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        raise ImportError(
            "faster-whisper is not installed. "
            "Run: pip install faster-whisper"
        )

    # Cache the model globally to avoid reloading on every turn
    global _whisper_model
    if _whisper_model is None or _whisper_model_size != model_size:
        logger.info("loading whisper model size=%s (first call, one-time)", model_size)
        _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
        globals()["_whisper_model_size"] = model_size

    buf = io.BytesIO(wav_bytes)
    segments, _ = _whisper_model.transcribe(buf, language="en", beam_size=1)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    logger.debug("whisper_transcript=%r", text)
    return text


_whisper_model = None
_whisper_model_size = None


# ── TTS backends ──────────────────────────────────────────────────────────────

def _tts_pyttsx3(text: str, sample_rate: int = 24000) -> bytes:
    """
    Synthesise speech using pyttsx3 (Windows SAPI / macOS AVSynth / Linux espeak).
    Returns raw PCM16 mono bytes.
    Runs synchronously — call via run_in_executor.
    """
    try:
        import pyttsx3  # type: ignore
    except ImportError:
        raise ImportError("pyttsx3 not installed. Run: pip install pyttsx3")

    import tempfile, os
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.setProperty("volume", 0.9)

    # Try to pick an Indian English voice if available
    voices = engine.getProperty("voices")
    for v in voices:
        if "india" in v.name.lower() or "heera" in v.name.lower() or "ravi" in v.name.lower():
            engine.setProperty("voice", v.id)
            break

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        engine.save_to_file(text, tmp_path)
        engine.runAndWait()
        with wave.open(tmp_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            src_rate = wf.getframerate()
            src_width = wf.getsampwidth()
            src_channels = wf.getnchannels()

        # Normalise to PCM16 mono at target sample_rate
        if src_width != 2:
            import audioop
            raw = audioop.lin2lin(raw, src_width, 2)
        if src_channels == 2:
            import audioop
            raw, _ = audioop.tomono(raw, 2, 0.5, 0.5)
        if src_rate != sample_rate:
            import audioop
            raw, _ = audioop.ratecv(raw, 2, 1, src_rate, sample_rate, None)
        return raw
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def _tts_edge(text: str, voice: str = "en-IN-NeerjaNeural") -> bytes:
    """
    Synthesise using edge-tts (free Microsoft Edge TTS, requires internet).
    Returns PCM16 24 kHz mono bytes.
    """
    try:
        import edge_tts  # type: ignore
    except ImportError:
        raise ImportError("edge-tts not installed. Run: pip install edge-tts")

    import tempfile, os
    communicate = edge_tts.Communicate(text, voice)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        await communicate.save(tmp_path)
        with wave.open(tmp_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            src_rate = wf.getframerate()
        if src_rate != 24000:
            import audioop
            raw, _ = audioop.ratecv(raw, 2, 1, src_rate, 24000, None)
        return raw
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _tts_kokoro(text: str, voice: str = "af_sky") -> bytes:
    """
    Synthesise using kokoro-onnx (high quality, CPU-friendly, fully local).
    Returns PCM16 24 kHz mono bytes.
    pip install kokoro-onnx
    """
    try:
        from kokoro_onnx import Kokoro  # type: ignore
    except ImportError:
        raise ImportError("kokoro-onnx not installed. Run: pip install kokoro-onnx")

    global _kokoro_model
    if _kokoro_model is None:
        _kokoro_model = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

    samples, sr = _kokoro_model.create(text, voice=voice, speed=1.0, lang="en-us")
    # kokoro returns float32 numpy array at sr Hz
    import numpy as np
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    raw = pcm16.tobytes()
    if sr != 24000:
        import audioop
        raw, _ = audioop.ratecv(raw, 2, 1, sr, 24000, None)
    return raw


_kokoro_model = None


async def _synthesise(text: str, backend: str, voice: str, sample_rate: int) -> bytes:
    """Dispatch to the configured TTS backend."""
    if not text.strip():
        return b""
    if backend == "edge-tts":
        return await _tts_edge(text, voice)
    if backend == "kokoro":
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _tts_kokoro, text, voice)
    # Default: pyttsx3
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _tts_pyttsx3, text, sample_rate)


# ── Ollama LLM client ─────────────────────────────────────────────────────────

class OllamaClient:
    """Thin async wrapper around Ollama /api/chat with tool calling."""

    def __init__(self, base_url: str, model: str) -> None:
        self._base = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(base_url=self._base, timeout=60.0)

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        stream: bool = True,
    ) -> AsyncIterator[dict]:
        """
        POST /api/chat and yield parsed NDJSON objects.
        Each object has keys: message, done, done_reason.
        When done=True the final object contains the full message.
        """
        payload = {
            "model": self._model,
            "messages": messages,
            "tools": tools,
            "stream": stream,
        }
        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            r = await self._client.get("/api/tags", timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False


# ── Main Engine ───────────────────────────────────────────────────────────────

# VAD: simple energy-based silence detector
_SILENCE_ENERGY_THRESHOLD = 200   # RMS below this = silence


class OllamaEngine(S2SEngine):
    """
    Cascaded local engine:  faster-whisper STT  →  Ollama LLM  →  pyttsx3/edge-tts/kokoro TTS

    Compatible with the same S2SEngine interface as the cloud engines.
    Set S2S_PROVIDER=ollama in .env to activate.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[OllamaClient] = None   # injected in connect() or by tests
        self._queue: asyncio.Queue[S2SEvent] = asyncio.Queue()
        self._connected = False

        # Audio accumulation buffer (raw PCM16 bytes from browser)
        self._audio_buf: bytearray = bytearray()
        self._last_audio_time: float = 0.0
        self._speech_active = False

        # Conversation history (Ollama stateless — we maintain it)
        self._messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        # Silence detection task
        self._vad_task: Optional[asyncio.Task] = None

        # Cancellation flag for barge-in
        self._cancelled = False

        # Pending tool call buffer (for multi-step tool chains)
        self._pending_tools: list[dict] = []

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        s = self._settings

        # Only create a new client if one hasn't been injected (e.g. for testing)
        if self._client is None:
            self._client = OllamaClient(s.ollama_base_url, s.ollama_model)

        # Verify Ollama is reachable
        if not await self._client.health():
            raise ConnectionError(
                f"Ollama is not running at {s.ollama_base_url}. "
                "Start it with: ollama serve"
            )

        self._connected = True
        session_id = f"ollama-{uuid.uuid4().hex[:8]}"
        logger.info("ollama_connected model=%s session=%s", s.ollama_model, session_id)
        await self._queue.put(SessionReady(session_id=session_id))

        # Start VAD watchdog
        self._vad_task = asyncio.create_task(self._vad_loop(), name="ollama_vad")

        # Emit greeting
        asyncio.create_task(self._respond_to_text("", is_greeting=True))

    async def disconnect(self) -> None:
        self._connected = False
        if self._vad_task:
            self._vad_task.cancel()
        if self._client:
            await self._client.close()
        logger.info("ollama_disconnected")

    # ── Sending (commands from the gateway) ───────────────────────────────────

    async def send(self, command: S2SCommand) -> None:
        if isinstance(command, AudioFrameIn):
            self._audio_buf.extend(command.data)
            self._last_audio_time = time.monotonic()
            energy = _rms_energy(command.data)
            if not self._speech_active and energy > _SILENCE_ENERGY_THRESHOLD:
                self._speech_active = True
                await self._queue.put(SpeechStarted())

        elif isinstance(command, CommitTurn):
            # Manual VAD commit — process whatever is buffered immediately
            await self._process_audio_turn()

        elif isinstance(command, CancelResponse):
            self._cancelled = True
            logger.debug("ollama_barge_in")

        elif isinstance(command, TruncateItem):
            pass   # Not applicable to cascaded pipeline

        elif isinstance(command, ToolResultIn):
            # Tool result arrives: add to messages and continue LLM generation
            asyncio.create_task(self._continue_after_tool(command))

    # ── VAD loop (silence detection) ─────────────────────────────────────────

    async def _vad_loop(self) -> None:
        """
        Poll every 100 ms. If we have audio and it's been silent for
        ollama_vad_silence_ms, treat the turn as complete and process it.
        """
        s = self._settings
        silence_threshold = s.ollama_vad_silence_ms / 1000.0
        try:
            while self._connected:
                await asyncio.sleep(0.1)
                if not self._audio_buf:
                    continue
                idle = time.monotonic() - self._last_audio_time
                if idle >= silence_threshold and self._speech_active:
                    self._speech_active = False
                    await self._queue.put(SpeechStopped())
                    await self._process_audio_turn()
        except asyncio.CancelledError:
            pass

    # ── Turn processing ───────────────────────────────────────────────────────

    async def _process_audio_turn(self) -> None:
        """STT → LLM → TTS for one complete caller turn."""
        if not self._audio_buf:
            return

        pcm16 = bytes(self._audio_buf)
        self._audio_buf.clear()
        self._cancelled = False

        # 1. STT ───────────────────────────────────────────────────────────────
        t_stt = time.monotonic()
        s = self._settings
        try:
            wav = _pcm16_to_wav_bytes(pcm16, s.audio_sample_rate_web)
            loop = asyncio.get_event_loop()
            transcript = await loop.run_in_executor(
                None, _transcribe_wav, wav, s.ollama_stt_model
            )
        except Exception as exc:
            logger.error("stt_error: %s", exc)
            await self._queue.put(EngineError(code="stt_error", message=str(exc)))
            return

        stt_ms = int((time.monotonic() - t_stt) * 1000)
        logger.info("stt_done text=%r latency_ms=%d", transcript[:60], stt_ms)

        if not transcript.strip():
            logger.debug("empty_transcript — skipping turn")
            return

        item_id = f"item-{uuid.uuid4().hex[:6]}"
        await self._queue.put(UserTranscript(text=transcript, item_id=item_id, is_final=True))

        # 2. LLM + TTS ─────────────────────────────────────────────────────────
        await self._respond_to_text(transcript, item_id=item_id)

    async def _respond_to_text(
        self,
        user_text: str,
        item_id: str = "",
        is_greeting: bool = False,
    ) -> None:
        """Run one LLM turn and stream TTS audio back."""
        s = self._settings

        if is_greeting:
            # For greeting, synthesise directly without an LLM call
            greet_item = f"item-{uuid.uuid4().hex[:6]}"
            greet_resp  = f"resp-{uuid.uuid4().hex[:6]}"
            await self._emit_tts(GREETING_TEXT, item_id=greet_item)
            await self._queue.put(TurnCompleted(response_id=greet_resp))
            return

        # Add caller message to history
        self._messages.append({"role": "user", "content": user_text})

        response_id = f"resp-{uuid.uuid4().hex[:6]}"
        item_id = item_id or f"item-{uuid.uuid4().hex[:6]}"

        # 3. Stream Ollama response ─────────────────────────────────────────────
        full_text = ""
        tool_calls: list[dict] = []

        try:
            async for chunk in self._client.chat(self._messages, OLLAMA_TOOLS):
                if self._cancelled:
                    logger.debug("ollama_cancelled")
                    break

                msg = chunk.get("message", {})
                content = msg.get("content", "")
                if content:
                    full_text += content
                    await self._queue.put(
                        AssistantTranscript(text=content, item_id=item_id, is_final=False)
                    )

                # Collect tool calls (may arrive in final chunk)
                if msg.get("tool_calls"):
                    tool_calls.extend(msg["tool_calls"])

                if chunk.get("done"):
                    # Final chunk — may also carry tool_calls
                    final_msg = chunk.get("message", {})
                    if final_msg.get("tool_calls"):
                        tool_calls = final_msg["tool_calls"]
                    break

        except Exception as exc:
            logger.exception("ollama_llm_error")
            await self._queue.put(EngineError(code="llm_error", message=str(exc)))
            return

        # 4. Handle tool calls ─────────────────────────────────────────────────
        if tool_calls:
            # Add assistant message with tool_calls to history
            self._messages.append({
                "role": "assistant",
                "content": full_text or "",
                "tool_calls": tool_calls,
            })

            for tc in tool_calls:
                fn = tc.get("function", {})
                call_id = tc.get("id") or f"call-{uuid.uuid4().hex[:8]}"
                name = fn.get("name", "")
                try:
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}

                await self._queue.put(ToolCallRequested(
                    call_id=call_id,
                    tool_name=name,
                    arguments=args,
                    item_id=item_id,
                ))
            return   # Gateway will call back via ToolResultIn

        # 5. No tool calls — emit TTS ───────────────────────────────────────────
        await self._queue.put(
            AssistantTranscript(text=full_text, item_id=item_id, is_final=True)
        )
        self._messages.append({"role": "assistant", "content": full_text})

        if full_text.strip() and not self._cancelled:
            await self._emit_tts(full_text, item_id=item_id, response_id=response_id)

        await self._queue.put(TurnCompleted(response_id=response_id))

    async def _continue_after_tool(self, cmd: ToolResultIn) -> None:
        """
        Called after the tool dispatcher returns a result.
        Adds the tool result to message history and continues LLM generation.
        """
        # Add tool result to history in Ollama format
        result_clean = {k: v for k, v in cmd.result.items() if not k.startswith("_")}
        self._messages.append({
            "role": "tool",
            "content": json.dumps(result_clean),
        })

        # Continue generation
        await self._respond_to_text("", item_id=f"item-{uuid.uuid4().hex[:6]}")

    # ── TTS emission ──────────────────────────────────────────────────────────

    async def _emit_tts(
        self,
        text: str,
        item_id: str = "",
        response_id: str = "",
    ) -> None:
        """Synthesise text and emit AudioDeltaOut chunks."""
        s = self._settings
        item_id = item_id or f"item-{uuid.uuid4().hex[:6]}"
        response_id = response_id or f"resp-{uuid.uuid4().hex[:6]}"

        try:
            pcm16 = await _synthesise(
                text,
                backend=s.ollama_tts_backend,
                voice=s.ollama_tts_voice,
                sample_rate=s.audio_sample_rate_web,
            )
        except Exception as exc:
            logger.error("tts_error: %s", exc)
            await self._queue.put(EngineError(code="tts_error", message=str(exc)))
            return

        if not pcm16:
            return

        # Emit in ~100 ms chunks
        chunk_bytes = int(s.audio_sample_rate_web * 0.1) * 2  # 100 ms of PCM16
        for i in range(0, len(pcm16), chunk_bytes):
            if self._cancelled:
                break
            chunk = pcm16[i:i + chunk_bytes]
            await self._queue.put(AudioDeltaOut(
                data=chunk,
                item_id=item_id,
                response_id=response_id,
            ))
            await asyncio.sleep(0.02)   # yield to event loop between chunks

    # ── Event iterator ────────────────────────────────────────────────────────

    async def events(self) -> AsyncIterator[S2SEvent]:  # type: ignore[override]
        while True:
            yield await self._queue.get()
