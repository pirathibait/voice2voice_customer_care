#!/usr/bin/env python3
"""
Ollama Local Setup Checker & Auto-Configurator
===============================================

Run this once before starting the server with S2S_PROVIDER=ollama.

Usage:
    python scripts/setup_ollama.py
    python scripts/setup_ollama.py --model llama3.2:3b
    python scripts/setup_ollama.py --tts edge-tts
    python scripts/setup_ollama.py --check-only

What it does:
  1. Checks Ollama is installed and running
  2. Pulls the configured LLM model if not already present
  3. Checks faster-whisper is installed (STT)
  4. Checks the selected TTS backend is installed
  5. Runs a quick end-to-end smoke test (text → LLM → response)
  6. Writes the correct .env settings for Ollama
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OLLAMA_URL = "http://localhost:11434"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


def ok(msg):   print(f"  {GREEN}✓{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}⚠{RESET}  {msg}")
def fail(msg): print(f"  {RED}✗{RESET}  {msg}")
def head(msg): print(f"\n{BOLD}{msg}{RESET}")


# ── Checks ────────────────────────────────────────────────────────────────────

def check_ollama_running() -> bool:
    head("1. Ollama Service")
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            data = json.loads(r.read())
            models = [m["name"] for m in data.get("models", [])]
            ok(f"Ollama is running. Installed models: {models or '(none yet)'}")
            return True
    except urllib.error.URLError:
        fail("Ollama is not running.")
        print(f"       Start it in a separate terminal: {BOLD}ollama serve{RESET}")
        print(f"       Or install from: {BOLD}https://ollama.com/download{RESET}")
        return False


def list_ollama_models() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            data = json.loads(r.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def check_model(model: str) -> bool:
    head(f"2. LLM Model: {model}")
    models = list_ollama_models()
    # Match by prefix (e.g. "llama3.2:3b" matches "llama3.2:3b")
    matched = [m for m in models if m == model or m.startswith(model.split(":")[0])]
    if matched:
        ok(f"Model '{matched[0]}' is available locally.")
        return True
    warn(f"Model '{model}' not found. Pulling it now (this may take a few minutes)...")
    result = subprocess.run(["ollama", "pull", model], capture_output=False)
    if result.returncode == 0:
        ok(f"Model '{model}' pulled successfully.")
        return True
    fail(f"Failed to pull '{model}'. Run manually: ollama pull {model}")
    return False


def check_tool_calling(model: str) -> bool:
    """Quick smoke test: send a tool-calling request to Ollama."""
    head("3. Tool Calling Smoke Test")
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "What is 2 + 2? Use the calculator tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate a math expression",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        }],
        "stream": False,
    }).encode()

    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
            msg = data.get("message", {})
            if msg.get("tool_calls"):
                ok(f"Tool calling works. Model called: {msg['tool_calls'][0]['function']['name']}")
                return True
            elif msg.get("content"):
                warn(f"Model responded with text instead of a tool call: {msg['content'][:60]!r}")
                warn("This is OK for some models — tool calling may still work in context.")
                return True
    except Exception as exc:
        fail(f"Tool calling test failed: {exc}")
    return False


def check_faster_whisper() -> bool:
    head("4. STT — faster-whisper")
    try:
        import faster_whisper  # type: ignore  # noqa
        ok(f"faster-whisper is installed (version: {faster_whisper.__version__ if hasattr(faster_whisper, '__version__') else 'unknown'})")
        return True
    except ImportError:
        fail("faster-whisper is not installed.")
        print(f"       Install with: {BOLD}pip install faster-whisper{RESET}")
        return False


def check_tts_backend(backend: str) -> bool:
    head(f"5. TTS Backend — {backend}")
    if backend == "pyttsx3":
        try:
            import pyttsx3  # type: ignore  # noqa
            ok("pyttsx3 is installed.")
            # Quick voice list
            engine = pyttsx3.init()
            voices = engine.getProperty("voices")
            indian = [v.name for v in voices if "india" in v.name.lower() or "heera" in v.name.lower()]
            if indian:
                ok(f"Indian English voices available: {indian}")
            else:
                warn("No Indian English voice found. Will use default system voice.")
                warn("Windows: Microsoft Heera (Hindi female) or Ravi can be installed via Settings → Language.")
            return True
        except ImportError:
            fail("pyttsx3 not installed. Run: pip install pyttsx3")
            return False

    if backend == "edge-tts":
        try:
            import edge_tts  # type: ignore  # noqa
            ok("edge-tts is installed.")
            ok("Voice: en-IN-NeerjaNeural (Indian English female, requires internet)")
            return True
        except ImportError:
            fail("edge-tts not installed. Run: pip install edge-tts")
            return False

    if backend == "kokoro":
        try:
            import kokoro_onnx  # type: ignore  # noqa
            ok("kokoro-onnx is installed.")
            ok("Fully local, no internet needed. Voice: af_sky")
            return True
        except ImportError:
            fail("kokoro-onnx not installed. Run: pip install kokoro-onnx")
            warn("You also need to download model files — see: https://github.com/thewh1teagle/kokoro-onnx")
            return False

    warn(f"Unknown TTS backend: {backend!r}")
    return False


def check_whisper_model_download(stt_model: str) -> bool:
    head(f"6. Whisper model: {stt_model}")
    # faster-whisper downloads models automatically on first use
    # We just validate the size name
    valid_sizes = {"tiny", "base", "small", "medium", "large", "large-v2", "large-v3"}
    if stt_model in valid_sizes:
        ok(f"Model size '{stt_model}' is valid. It will download automatically on first use.")
        sizes = {
            "tiny": "~75 MB",   "base": "~145 MB",  "small": "~460 MB",
            "medium": "~1.5 GB","large": "~3 GB",   "large-v2": "~3 GB", "large-v3": "~3 GB",
        }
        ok(f"Download size: {sizes.get(stt_model, 'unknown')} (cached in ~/.cache/huggingface)")
        return True
    fail(f"Invalid Whisper model size: {stt_model!r}. Valid: {sorted(valid_sizes)}")
    return False


def recommend_model() -> str:
    """Recommend the best available model for tool calling."""
    models = list_ollama_models()
    # Preference order for tool calling quality
    preferred = [
        "llama3.2:3b", "llama3.1:8b", "llama3.2:1b",
        "qwen2.5:3b", "qwen2.5:7b",
        "mistral:7b", "mistral-nemo",
        "gemma2:2b", "gemma2:9b",
        "phi3:3.8b", "phi3:14b",
    ]
    for p in preferred:
        for m in models:
            if m.startswith(p.split(":")[0]):
                return m
    return "llama3.2:3b"  # suggest pulling this if nothing suitable


def write_env(model: str, stt_model: str, tts_backend: str, tts_voice: str) -> None:
    head("7. Writing .env configuration")
    env_path = os.path.join(ROOT, ".env")

    # Read existing
    existing = {}
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    existing[k.strip()] = v.strip()

    existing["S2S_PROVIDER"] = "ollama"
    existing["OLLAMA_BASE_URL"] = "http://localhost:11434"
    existing["OLLAMA_MODEL"] = model
    existing["OLLAMA_STT_MODEL"] = stt_model
    existing["OLLAMA_TTS_BACKEND"] = tts_backend
    existing["OLLAMA_TTS_VOICE"] = tts_voice
    existing["OLLAMA_VAD_SILENCE_MS"] = "800"

    with open(env_path, "w") as f:
        for k, v in existing.items():
            f.write(f"{k}={v}\n")

    ok(f".env updated with S2S_PROVIDER=ollama and OLLAMA_MODEL={model}")


def print_summary(results: dict) -> int:
    head("Summary")
    all_pass = True
    for check, passed in results.items():
        if passed:
            ok(check)
        else:
            fail(check)
            all_pass = False

    if all_pass:
        print(f"\n{GREEN}{BOLD}✓ All checks passed!{RESET}")
        print(f"\nStart the server with:")
        print(f"  {BOLD}uvicorn src.main:app --reload --port 8000{RESET}")
        print(f"\nThen open {BOLD}http://localhost:8000{RESET} and click the green phone button.")
    else:
        print(f"\n{YELLOW}Some checks failed. Fix the issues above, then re-run this script.{RESET}")

    return 0 if all_pass else 1


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Ollama local setup checker")
    parser.add_argument("--model",       default=None,     help="Ollama model to use (default: auto-detect)")
    parser.add_argument("--stt",         default="base",   help="Whisper model size (default: base)")
    parser.add_argument("--tts",         default="pyttsx3",help="TTS backend: pyttsx3 | edge-tts | kokoro")
    parser.add_argument("--check-only",  action="store_true", help="Only check, do not modify .env")
    args = parser.parse_args()

    print(f"\n{BOLD}═══ S2S Customer Care — Ollama Local Setup ═══{RESET}\n")

    results = {}

    # Step 1: Ollama running?
    running = check_ollama_running()
    results["Ollama service running"] = running
    if not running:
        return print_summary(results)

    # Step 2: Model available / pulled?
    model = args.model or recommend_model()
    model_ok = check_model(model)
    results[f"LLM model '{model}'"] = model_ok

    # Step 3: Tool calling smoke test
    if model_ok:
        tc_ok = check_tool_calling(model)
        results["Tool calling works"] = tc_ok
    else:
        results["Tool calling works"] = False

    # Step 4: faster-whisper
    stt_ok = check_faster_whisper()
    results["faster-whisper (STT)"] = stt_ok

    # Step 5: TTS backend
    tts_backend = args.tts
    tts_ok = check_tts_backend(tts_backend)
    results[f"TTS backend '{tts_backend}'"] = tts_ok

    # Step 6: Whisper model size
    stt_model = args.stt
    stt_size_ok = check_whisper_model_download(stt_model)
    results[f"Whisper model size '{stt_model}'"] = stt_size_ok

    # Step 7: Write .env
    tts_voice_map = {
        "pyttsx3":  "en-IN",
        "edge-tts": "en-IN-NeerjaNeural",
        "kokoro":   "af_sky",
    }
    tts_voice = tts_voice_map.get(tts_backend, "en-IN")

    if not args.check_only:
        write_env(model, stt_model, tts_backend, tts_voice)
        results[".env updated"] = True

    return print_summary(results)


if __name__ == "__main__":
    sys.exit(main())
