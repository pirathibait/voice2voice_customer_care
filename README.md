# S2S E-Commerce Customer Care

A **greenfield, production-ready Native Speech-to-Speech (S2S)** AI customer care system for e-commerce. A single multimodal S2S model consumes live caller audio and streams spoken audio back — no chained STT→LLM→TTS pipeline.

```
Caller ──► FastAPI Gateway ──► S2S Engine (Azure/OpenAI/Gemini/Local/Mock)
                │                      │
                │◄── Audio stream ◄────┤
                │                      │
                └──► Tool Dispatcher ──► OMS / Policy / FAQ
```

**Target latency:** p50 ≤ 700 ms · p95 ≤ 1 200 ms · Barge-in ≤ 300 ms

---

## Project Structure

```
s2s-customer-care/
├─ src/
│  ├─ config/           Pydantic settings — all env vars with provider presets
│  ├─ gateway/          Transport layer (browser WebSocket + telephony WebSocket)
│  │  ├─ web_ws.py      Browser handler — PCM16 24 kHz
│  │  ├─ telephony_ws.py Twilio / ACS handler — G.711 µ-law 8 kHz (Phase 2)
│  │  └─ codecs.py      PCM16 ↔ G.711 conversion + resampling
│  ├─ s2s/              S2S provider abstraction (pluggable adapter pattern)
│  │  ├─ base.py        Normalized event types + abstract S2SEngine interface
│  │  ├─ openai_realtime.py  Azure OpenAI Realtime + OpenAI Realtime (shared protocol)
│  │  ├─ gemini_live.py Google Gemini Live adapter
│  │  ├─ local_gpu.py   Self-hosted GPU adapter (Ultravox / Qwen2.5-Omni)
│  │  ├─ mock_engine.py Deterministic offline mock — dev/CI with zero API keys
│  │  └─ factory.py     Creates the right engine from S2S_PROVIDER setting
│  ├─ session/          Core call orchestration
│  │  ├─ call_session.py  State machine + tool routing + barge-in coordination
│  │  ├─ barge_in.py    Playback clock — accurate ms offset for item truncation
│  │  └─ guardrails.py  Idle timeout, max duration, PII redaction
│  ├─ domain/           Pure e-commerce logic — zero dependency on audio/HTTP
│  │  ├─ policies.py    Return window, cancellation, verification, escalation rules
│  │  ├─ prompts.py     Voice persona, pronunciation rules, system instructions
│  │  ├─ tools.py       Tool registry (JSON schemas) + server-side dispatcher
│  │  └─ adapters/      OMS client — mock JSON (POC) → real HTTP (production)
│  ├─ observability/    Structured JSONL audit logs + in-memory telemetry
│  └─ main.py           FastAPI app entrypoint
├─ client/              Browser voice client (AudioWorklet 24 kHz + live dashboard)
├─ eval/                Accuracy & quality evaluation suite
│  ├─ scenarios.py      12 declarative multi-turn test scenarios
│  ├─ run_scenarios.py  Scenario runner + scoring engine
│  ├─ replay_audio.py   WAV file replay evaluator
│  └─ judge.py          LLM-as-a-judge groundedness checker
├─ tests/               Unit tests (policies, tools, guardrails, barge-in, mock engine)
├─ infra/               Dockerfile, docker-compose, Azure Container Apps Bicep
└─ .github/workflows/   CI pipeline (test + lint + docker build)
```

---

## Quick Start — Local Dev (No API Keys Needed)

```bash
# 1. Clone and enter the project
cd s2s-customer-care

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure — copy the example and edit if needed
copy .env.example .env
# Default S2S_PROVIDER=mock works with zero API keys

# 5. Start the backend
uvicorn src.main:app --reload --port 8000

# 6. Open the browser voice client
# Navigate to http://localhost:8000
# Click the green phone button to start a call
```

> **Browser mic note:** Chrome requires HTTPS for `getUserMedia`. For local dev,
> use `http://localhost` (localhost is exempt) or run behind nginx with a self-signed cert.

---

## Running with a Real S2S Provider

### Azure OpenAI Realtime (recommended)

```env
S2S_PROVIDER=azure
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o-realtime-preview
```

### OpenAI Realtime

```env
S2S_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

### Google Gemini Live

```env
S2S_PROVIDER=gemini
GOOGLE_API_KEY=your-google-key
```

### Local GPU (Ultravox / Qwen2.5-Omni via vLLM)

```env
S2S_PROVIDER=local-gpu
LOCAL_S2S_URL=ws://localhost:8001/ws/s2s
```
Requires NVIDIA GPU ≥ 16 GB VRAM. Start your local inference server first.

---

## 🦙 Ollama Local Setup (No API Keys, No GPU Required)

**Ollama does not implement the OpenAI Realtime WebSocket protocol.**
Instead, the `ollama` provider uses a **cascaded local pipeline**:

```
Browser mic
    │  PCM16 audio frames
    ▼
faster-whisper  (STT — CPU, runs locally)
    │  transcript text
    ▼
Ollama LLM  (tool calling via /api/chat)
    │  text + optional tool calls
    ▼
Tool dispatcher  (same server-side auth as cloud engines)
    │  tool JSON → LLM continues
    ▼
pyttsx3 / edge-tts / kokoro  (TTS — CPU, runs locally)
    │  PCM16 audio
    ▼
Browser speaker
```

**What you get:** Full tool calling, identity verification, return/cancel flows, policy queries — all running on your laptop. No API keys, no GPU needed.

**Trade-off vs native S2S:** ~300–600 ms of extra STT+TTS overhead. Total response latency is typically 2–4 s on a modern laptop vs 700 ms with a cloud provider.

### Prerequisites

1. **Ollama installed and running**
   ```bash
   # Install from https://ollama.com/download
   ollama serve          # starts the Ollama daemon
   ```

2. **A tool-calling LLM pulled**
   ```bash
   ollama pull llama3.2:3b    # 2 GB — recommended, fast
   # OR
   ollama pull qwen2.5:3b     # 2 GB — also excellent at tool calling
   # OR
   ollama pull llama3.1:8b    # 5 GB — highest quality
   ```

3. **Ollama-specific Python dependencies**
   ```bash
   pip install -r requirements-ollama.txt
   # Installs: faster-whisper, pyttsx3
   ```

### Quick Start

```bash
# Option A — run the automated setup checker (recommended)
python scripts/setup_ollama.py

# Option B — manual setup
copy .env.ollama .env        # Windows
# cp .env.ollama .env        # Linux/Mac

# Edit .env to match your pulled model, then:
uvicorn src.main:app --reload --port 8000

# Open http://localhost:8000 and click the green phone button
```

### Choosing a TTS Backend

| Backend | Quality | Requires internet | Install |
|---|---|---|---|
| `pyttsx3` | OK (OS voices) | No | already in `requirements-ollama.txt` |
| `edge-tts` | High (Neerja/Prabhat en-IN) | Yes | `pip install edge-tts` |
| `kokoro` | High (fully local) | No | `pip install kokoro-onnx` |

Switch by setting `OLLAMA_TTS_BACKEND=edge-tts` in `.env`.

For the best Indian English voice with no cloud dependency:
```bash
pip install kokoro-onnx
# Update .env:
OLLAMA_TTS_BACKEND=kokoro
OLLAMA_TTS_VOICE=af_sky
```

### Choosing a Whisper Model Size

| Size | RAM | Accuracy | Speed |
|---|---|---|---|
| `tiny` | 75 MB | Low | Fastest |
| `base` | 145 MB | Good | Fast (recommended for dev) |
| `small` | 460 MB | Better | Moderate (recommended for demos) |
| `medium` | 1.5 GB | High | Slow on CPU |

Models download automatically on first use from HuggingFace.

### VAD Tuning

The `OLLAMA_VAD_SILENCE_MS` setting controls how long of silence triggers end-of-turn processing. If the agent:
- **Cuts you off mid-sentence** → increase to 1200–1500 ms
- **Waits too long after you stop** → decrease to 500–600 ms

### Recommended Ollama Models for Tool Calling

| Model | Size | Tool Calling | Notes |
|---|---|---|---|
| `llama3.2:3b` | 2 GB | ✓ Good | Best balance — start here |
| `qwen2.5:3b` | 2 GB | ✓ Good | Strong at structured JSON |
| `llama3.1:8b` | 5 GB | ✓ Excellent | Best quality, needs more RAM |
| `mistral-nemo` | 7 GB | ✓ Good | Multilingual |
| `phi3:3.8b` | 2.3 GB | △ OK | May miss complex tool chains |

> **Note:** Very small models like `tinyllama` or `gemma:2b` do not reliably produce valid tool call JSON. Stick to the models listed above.

### Architecture Comparison

| | Ollama (cascaded) | Azure/OpenAI Realtime (native S2S) |
|---|---|---|
| API key needed | ❌ No | ✅ Yes |
| GPU needed | ❌ No | ❌ No (cloud) |
| Response latency | ~2–4 s | ~0.5–1 s |
| Barge-in accuracy | △ Approximate | ✓ Exact (ms-level) |
| Tool calling | ✓ Full | ✓ Full |
| Works offline | ✓ Yes (pyttsx3/kokoro) | ❌ No |
| Data leaves your machine | ❌ Never | ✅ Sent to cloud |

---

## Running Tests

```bash
# Full unit + integration test suite
pytest tests/ -v

# Single test file
pytest tests/test_policies.py -v

# With async tests (pytest-asyncio)
pytest tests/test_guardrails.py tests/test_mock_engine.py -v
```

---

## Running the Eval Suite

```bash
# Run all 12 declarative scenarios against the tool dispatcher (no API key)
python -m eval.run_scenarios

# Filter by tag
python -m eval.run_scenarios --tags happy_path
python -m eval.run_scenarios --tags adversarial

# Run a single scenario
python -m eval.run_scenarios --scenario S06-unverified-order-access-blocked

# Output as JSON (for CI integration)
python -m eval.run_scenarios --json

# Audio replay eval (requires .wav + .json files in eval/audio_samples/)
python -m eval.replay_audio --samples eval/audio_samples/
```

---

## Docker

```bash
# Build and run with docker-compose (mock mode, no API keys needed)
docker compose -f infra/docker-compose.yml up --build

# Run with Azure provider
S2S_PROVIDER=azure docker compose -f infra/docker-compose.yml up

# Build image only
docker build -f infra/Dockerfile -t s2s-customer-care:latest .
```

---

## Architecture Decisions

### Why Backend-Relay WebSocket (not direct WebRTC)?

The backend relays audio between the caller and S2S provider so that:
- API keys, tool execution, guardrails, and audit logs stay server-side
- The same pipeline handles both browser WebSocket and telephony (Twilio/ACS G.711)
- Zero client-side changes when switching S2S providers

### Why pluggable S2SEngine adapter?

`src/s2s/base.py` defines a normalized event set. Every provider adapter translates
vendor-specific wire messages into these events. Switching from Azure to Gemini
requires only changing `S2S_PROVIDER` in `.env`.

### Authorization model

Tool execution is **always server-side**. The S2S model requests a tool call;
the server checks authorization before executing. `get_order_status`,
`initiate_return`, and `cancel_order` all require the order ID to be present
in the server-side `verified_orders` set — a claim from the model alone is
never sufficient.

---

## Accuracy Targets

| Dimension | POC Target | Production Target |
|---|---|---|
| Spoken entity accuracy (order IDs, digits) | ≥ 95 % | ≥ 98 % |
| Tool & policy accuracy | ≥ 90 % | ≥ 98 % |
| Response groundedness | ≥ 95 % | ≥ 99 % |
| Latency p50 / p95 | ≤ 700 / 1 200 ms | ≤ 700 / 1 200 ms |
| Containment (Tier-1, no escalation) | ≥ 65 % | ≥ 75 % |

---

## Supported Tools

| Tool | Requires Verification | Policy Guard |
|---|---|---|
| `verify_customer` | — | Normalizes spoken digits; generic failure prevents enumeration |
| `get_order_status` | ✓ | Rejects unverified order IDs |
| `initiate_return` | ✓ | 7-day window, delivered status, non-returnable categories, explicit confirmation |
| `cancel_order` | ✓ | Processing status only, explicit confirmation |
| `search_policy` | — | Retrieval from approved FAQ only |
| `escalate_to_human` | — | Creates ticket, triggers warm transfer |

---

## Mock Orders (POC)

| Order ID | Phone Last 4 | Status | Product |
|---|---|---|---|
| ORD-1001 | 1234 | Delivered | Sony WH-1000XM5 Headphones |
| ORD-1002 | 5678 | Shipped | Nike Air Max 270 |
| ORD-1003 | 9012 | Processing | Instant Noodles (consumable) |
| ORD-1004 | 3456 | Delivered (old) | Lakme Foundation |

---

## Implementation Phases

| Phase | Status | Scope |
|---|---|---|
| **Phase 1** | ✅ Done | Domain logic, policies, tools, session state, unit tests |
| **Phase 2** | ✅ Done | S2S engine adapters (Azure/OpenAI/Gemini/LocalGPU/Mock), barge-in, FastAPI gateway, observability |
| **Phase 2b** | ✅ Done | Ollama cascaded engine (faster-whisper STT + Ollama LLM + pyttsx3/edge-tts/kokoro TTS) |
| **Phase 3** | ✅ Done | Browser voice client (AudioWorklet + live dashboard) |
| **Phase 4** | ✅ Done | Eval harness (scenarios, audio replay, LLM judge) |
| **Phase 5** | 🔲 Ready | Cloud deploy (Bicep), telephony (Twilio/ACS), warm handoff |

---

## Production Checklist

- [ ] Set `S2S_PROVIDER=azure` and configure Key Vault references for secrets
- [ ] Deploy to Azure Container Apps in same region as Azure OpenAI Realtime
- [ ] Enable Redis (`REDIS_URL`) for multi-replica session state
- [ ] Wire real OMS HTTP client in `src/domain/adapters/oms_client.py`
- [ ] Add AI disclosure message at call start (legal requirement in many regions)
- [ ] Enable automated PII scrubbing before logs reach Log Analytics
- [ ] Run `eval/replay_audio.py` against 50–100 real audio clips to baseline accuracy
- [ ] Set call-start disclosure message per local telecom regulations
- [ ] Configure Twilio/ACS webhook to point at `/ws/telephony`
