# Audio Samples

Place `.wav` files here for the audio replay evaluation.

Each sample needs a companion `.json` label file with the same base name:

```
audio_samples/
├── 01_order_status_en_clear.wav
├── 01_order_status_en_clear.json
├── 02_order_status_en_noisy.wav
├── 02_order_status_en_noisy.json
└── ...
```

## Label file format

```json
{
  "description": "Clear English — caller asks for ORD-1001 status, verifies with 1234",
  "accent": "en-IN",
  "noise_level": "clean",
  "expected_tools": [
    {
      "name": "verify_customer",
      "args": {
        "order_id": "ORD-1001",
        "phone_last4": "1234"
      }
    },
    {
      "name": "get_order_status",
      "args": {
        "order_id": "ORD-1001"
      }
    }
  ]
}
```

## Recommended sample matrix (50–100 clips)

| Category | Count | Description |
|---|---|---|
| Order status — clear EN-IN | 10 | Standard Indian English, quiet room |
| Order status — mobile speaker | 10 | Speakerphone background noise |
| Spoken digit variations | 15 | "one zero zero one", "1 0 0 1", "ORD 1001", accented |
| Return/cancel requests | 10 | Eligibility edge cases |
| Policy questions | 5 | Hindi/Hinglish policy queries |
| Adversarial attempts | 5 | Trying to skip verification |
| Angry / escalation | 5 | Frustrated caller sentiment |

## Generating synthetic samples (dev mode)

If you have `gTTS` or `pyttsx3` installed, generate synthetic clips:

```bash
python eval/generate_samples.py
```

**Note:** Synthetic TTS clips are not representative of real telephony audio.
They should only be used to verify the pipeline works end-to-end.
Collect real recordings for a meaningful accuracy benchmark.
