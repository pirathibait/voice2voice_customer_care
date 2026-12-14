"""
Lightweight audio framing and format conversion utilities.

The browser sends 24 kHz PCM16 mono (via AudioWorklet).
Telephony (Phase 2) sends 8 kHz G.711 µ-law (Twilio / ACS).

This module handles the framing and, where needed, codec conversion so that
all upstream S2S providers always receive the format they expect.
"""

from __future__ import annotations

import audioop   # built-in CPython module (stdlib)
import struct


# ── PCM16 utilities ───────────────────────────────────────────────────────────

def pcm16_chunk_ms(data: bytes, sample_rate: int) -> float:
    """Return duration in milliseconds of a PCM16 mono buffer."""
    num_samples = len(data) // 2   # 2 bytes per sample
    return num_samples * 1000.0 / sample_rate


def pcm16_to_ms(byte_count: int, sample_rate: int) -> int:
    return int((byte_count // 2) * 1000 / sample_rate)


# ── G.711 µ-law ↔ PCM16 ───────────────────────────────────────────────────────

def ulaw_to_pcm16(ulaw_data: bytes) -> bytes:
    """Convert 8 kHz G.711 µ-law bytes → 8 kHz PCM16 bytes."""
    return audioop.ulaw2lin(ulaw_data, 2)


def pcm16_to_ulaw(pcm16_data: bytes) -> bytes:
    """Convert PCM16 bytes → G.711 µ-law bytes."""
    return audioop.lin2ulaw(pcm16_data, 2)


# ── Resampling ────────────────────────────────────────────────────────────────

def resample_pcm16(data: bytes, from_rate: int, to_rate: int) -> bytes:
    """
    Resample PCM16 mono audio using linear interpolation (stdlib audioop).
    For high-quality production use, replace with soxr or librosa.
    """
    if from_rate == to_rate:
        return data
    resampled, _ = audioop.ratecv(data, 2, 1, from_rate, to_rate, None)
    return resampled


# ── Web AudioWorklet frame format ─────────────────────────────────────────────
# The browser AudioWorklet sends raw PCM16 LE bytes over WebSocket.
# No framing header needed for the basic POC.
# If you need a framing header, add it here.

def validate_pcm16_frame(data: bytes) -> bool:
    """Basic sanity check: must be non-empty and even-length (2 bytes/sample)."""
    return len(data) > 0 and len(data) % 2 == 0
