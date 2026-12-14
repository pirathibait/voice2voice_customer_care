/**
 * AudioWorklet processor — runs on the dedicated audio thread.
 *
 * INPUT path (mic → server):
 *   Receives 128-sample Float32 frames from the browser mic at the audio
 *   context sample rate. Accumulates them into ~100 ms PCM16 chunks, then
 *   posts them to the main thread via MessageChannel.
 *
 * OUTPUT path (server → speaker):
 *   Receives PCM16 chunks posted from the main thread, converts to Float32,
 *   and plays them back gaplessly via an internal ring buffer.
 */

const TARGET_CHUNK_SAMPLES = 2400;   // 100 ms @ 24 kHz

class S2SProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Input accumulator
    this._inBuf = new Float32Array(TARGET_CHUNK_SAMPLES);
    this._inPos = 0;

    // Output ring buffer (holds ~2 s of audio)
    this._ringBuf = new Float32Array(48000);
    this._writePos = 0;
    this._readPos = 0;

    this.port.onmessage = (e) => this._onMessage(e.data);
  }

  _onMessage(msg) {
    if (msg.type === 'audio_out') {
      // PCM16 Int16Array → Float32
      const int16 = new Int16Array(msg.buffer);
      for (let i = 0; i < int16.length; i++) {
        this._ringBuf[this._writePos % this._ringBuf.length] = int16[i] / 32768.0;
        this._writePos++;
      }
    }
  }

  process(inputs, outputs) {
    const input = inputs[0]?.[0];
    const output = outputs[0]?.[0];

    // ── Capture mic input ────────────────────────────────────────────────────
    if (input) {
      for (let i = 0; i < input.length; i++) {
        this._inBuf[this._inPos++] = input[i];
        if (this._inPos >= TARGET_CHUNK_SAMPLES) {
          // Convert Float32 → PCM16
          const pcm16 = new Int16Array(TARGET_CHUNK_SAMPLES);
          for (let j = 0; j < TARGET_CHUNK_SAMPLES; j++) {
            const s = Math.max(-1, Math.min(1, this._inBuf[j]));
            pcm16[j] = s < 0 ? s * 0x8000 : s * 0x7FFF;
          }
          this.port.postMessage({ type: 'audio_in', buffer: pcm16.buffer }, [pcm16.buffer]);
          this._inPos = 0;
        }
      }
    }

    // ── Playback ring buffer → speaker output ────────────────────────────────
    if (output) {
      const available = this._writePos - this._readPos;
      for (let i = 0; i < output.length; i++) {
        if (this._readPos < this._writePos) {
          output[i] = this._ringBuf[this._readPos % this._ringBuf.length];
          this._readPos++;
        } else {
          output[i] = 0;   // silence when buffer is empty
        }
      }
    }

    return true;   // keep processor alive
  }
}

registerProcessor('s2s-processor', S2SProcessor);
