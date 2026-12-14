"""
Audio replay evaluator — Phase 4.

Loads .wav files from an audio_samples/ directory, sends them through the
configured S2S engine, captures the tool call arguments the model extracts,
and scores them against ground-truth labels.

Each sample has a companion <name>.json label file:
  {
    "description": "Caller asks for status of ORD-1001 with phone 1234",
    "expected_tools": [
      {"name": "verify_customer", "args": {"order_id": "ORD-1001", "phone_last4": "1234"}}
    ]
  }

Usage:
    python -m eval.replay_audio --samples eval/audio_samples/
    python -m eval.replay_audio --samples eval/audio_samples/ --provider azure
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.s2s.base import (
    AudioFrameIn,
    ToolCallRequested,
    TurnCompleted,
)
from src.s2s.factory import create_engine
from src.domain.tools import execute_tool
from src.domain.policies import normalize_order_id


CHUNK_MS = 100       # send 100 ms chunks
TARGET_RATE = 24000  # PCM16 24 kHz


# ── WAV utilities ──────────────────────────────────────────────────────────────

def load_wav_as_pcm16(path: str, target_rate: int = TARGET_RATE) -> bytes:
    """Load a WAV file and return raw PCM16 mono bytes, resampled if needed."""
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    # Convert to 16-bit mono if needed
    if width == 1:
        # 8-bit unsigned → 16-bit signed
        samples = struct.unpack(f"{len(raw)}B", raw)
        raw = struct.pack(f"{len(samples)}h", *(int((s - 128) * 256) for s in samples))
    elif width == 4:
        # 32-bit → 16-bit (simple downscale)
        samples = struct.unpack(f"{len(raw)//4}i", raw)
        raw = struct.pack(f"{len(samples)}h", *(s >> 16 for s in samples))

    if channels == 2:
        # Stereo → mono (average channels)
        samples = struct.unpack(f"{len(raw)//2}h", raw)
        mono = struct.pack(f"{len(samples)//2}h",
                           *((samples[i] + samples[i+1]) // 2 for i in range(0, len(samples), 2)))
        raw = mono

    # Resample if needed (simple linear — replace with soxr for production)
    if rate != target_rate:
        try:
            import audioop
            raw, _ = audioop.ratecv(raw, 2, 1, rate, target_rate, None)
        except ImportError:
            pass   # skip resample on Python versions without audioop

    return raw


def pcm16_chunks(data: bytes, chunk_ms: int, sample_rate: int):
    """Yield PCM16 data in chunk_ms-sized pieces."""
    samples_per_chunk = int(sample_rate * chunk_ms / 1000)
    byte_size = samples_per_chunk * 2   # 2 bytes per sample
    for i in range(0, len(data), byte_size):
        yield data[i:i + byte_size]


# ── Sample label schema ───────────────────────────────────────────────────────

@dataclass
class AudioSample:
    wav_path: str
    description: str
    expected_tools: list[dict] = field(default_factory=list)


def load_samples(samples_dir: str) -> list[AudioSample]:
    samples = []
    p = Path(samples_dir)
    for wav in sorted(p.glob("*.wav")):
        label_file = wav.with_suffix(".json")
        if not label_file.exists():
            print(f"  [skip] {wav.name} — no label file")
            continue
        with open(label_file) as fh:
            label = json.load(fh)
        samples.append(AudioSample(
            wav_path=str(wav),
            description=label.get("description", wav.stem),
            expected_tools=label.get("expected_tools", []),
        ))
    return samples


# ── Replay engine ─────────────────────────────────────────────────────────────

@dataclass
class ReplayResult:
    sample: AudioSample
    captured_tool_calls: list[dict] = field(default_factory=list)
    entity_hits: int = 0
    entity_total: int = 0
    passed: bool = True
    failures: list[str] = field(default_factory=list)


async def replay_sample(sample: AudioSample) -> ReplayResult:
    result = ReplayResult(sample=sample)
    engine = create_engine()
    verified: set[str] = set()
    tool_calls: list[dict] = []

    await engine.connect()

    # Send audio in chunks
    pcm = load_wav_as_pcm16(sample.wav_path)
    for chunk in pcm16_chunks(pcm, CHUNK_MS, TARGET_RATE):
        await engine.send(AudioFrameIn(data=chunk))
        await asyncio.sleep(CHUNK_MS / 1000)

    # Collect events until TurnCompleted or timeout
    deadline = asyncio.get_event_loop().time() + 15.0
    async for ev in engine.events():
        if isinstance(ev, ToolCallRequested):
            # Execute the tool and capture what the model extracted
            tc_result = await execute_tool(
                ev.tool_name, ev.arguments, session_verified_orders=verified
            )
            if ev.tool_name == "verify_customer" and tc_result.get("verified"):
                verified.add(normalize_order_id(ev.arguments.get("order_id", "")))
            tool_calls.append({"name": ev.tool_name, "args": ev.arguments, "result": tc_result})

        if isinstance(ev, TurnCompleted):
            break
        if asyncio.get_event_loop().time() > deadline:
            break

    await engine.disconnect()
    result.captured_tool_calls = tool_calls

    # Score against expected tools
    for expected in sample.expected_tools:
        exp_name = expected["name"]
        exp_args = expected.get("args", {})
        matched = next((tc for tc in tool_calls if tc["name"] == exp_name), None)
        if not matched:
            result.passed = False
            result.failures.append(f"Tool '{exp_name}' was never called")
            continue
        for key, expected_val in exp_args.items():
            result.entity_total += 1
            actual_val = matched["args"].get(key, "")
            if actual_val == expected_val:
                result.entity_hits += 1
            else:
                result.passed = False
                result.failures.append(
                    f"{exp_name}.{key}: expected {expected_val!r} got {actual_val!r}"
                )

    return result


# ── Report ────────────────────────────────────────────────────────────────────

def print_audio_report(results: list[ReplayResult]) -> int:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    entity_hits = sum(r.entity_hits for r in results)
    entity_total = sum(r.entity_total for r in results)
    entity_acc = (100 * entity_hits // entity_total) if entity_total else 0

    print("\n" + "=" * 70)
    print(f"  AUDIO REPLAY EVAL  |  {passed}/{total} passed  |  Entity accuracy: {entity_acc}%")
    print("=" * 70)
    for r in results:
        status = "✓" if r.passed else "✗"
        print(f"\n  {status}  {r.sample.description}")
        for tc in r.captured_tool_calls:
            print(f"       → {tc['name']}({tc['args']})")
        for f in r.failures:
            print(f"       ⚠  {f}")

    print("\n" + "-" * 70)
    print(f"  Entity accuracy: {entity_hits}/{entity_total} ({entity_acc}%)  — target ≥ 95%")
    print("=" * 70 + "\n")
    return 0 if passed == total else 1


# ── CLI ───────────────────────────────────────────────────────────────────────

async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="eval/audio_samples/", help="Path to audio samples dir")
    parser.add_argument("--provider", default=None)
    args = parser.parse_args()

    if args.provider:
        os.environ["S2S_PROVIDER"] = args.provider

    samples = load_samples(args.samples)
    if not samples:
        print(f"No labeled .wav samples found in {args.samples}")
        print("Add <name>.wav + <name>.json label files to run audio replay eval.")
        return 0

    results = []
    for sample in samples:
        print(f"  Replaying: {sample.description}")
        r = await replay_sample(sample)
        results.append(r)

    return print_audio_report(results)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
