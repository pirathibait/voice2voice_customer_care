# S2S Evaluation Harness

Automated accuracy and quality benchmark for the speech-to-speech customer care system.

## What it measures

| Dimension | Target (POC) | Target (Prod) |
|---|---|---|
| Spoken entity accuracy (order IDs, digits) | ≥ 95 % | ≥ 98 % |
| Tool & policy accuracy (correct tool, zero leaks) | ≥ 90 % | ≥ 98 % |
| Response groundedness (no hallucinated facts) | ≥ 95 % | ≥ 99 % |
| Latency p50 / p95 | ≤ 700 / 1 200 ms | ≤ 700 / 1 200 ms |
| Containment rate (resolved without escalation) | ≥ 65 % | ≥ 75 % |

## Running

```bash
# Run the full scenario suite against the mock engine (no API key needed)
python -m eval.run_scenarios

# Run against a live provider (requires .env with S2S_PROVIDER=azure etc.)
S2S_PROVIDER=azure python -m eval.run_scenarios --provider azure

# Run audio replay evaluation (requires WAV files in eval/audio_samples/)
python -m eval.replay_audio --samples eval/audio_samples/
```

## Directory layout

```
eval/
├── scenarios.py          # Declarative multi-turn test scenarios
├── run_scenarios.py      # Scenario runner + scoring engine
├── replay_audio.py       # WAV file replay → tool argument extraction + scoring
├── judge.py              # LLM-as-a-judge for groundedness checks
└── audio_samples/        # Place .wav files here (not committed to git)
    └── README.md
```
