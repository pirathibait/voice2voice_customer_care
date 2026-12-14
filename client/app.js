/**
 * S2S Browser Voice Client
 *
 * Connects to ws[s]://<host>/ws/call, streams 24 kHz PCM16 mic audio,
 * plays back bot audio, and renders a live transcript + metrics dashboard.
 */

// ── Config ────────────────────────────────────────────────────────────────────

const WS_URL = (() => {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/ws/call`;
})();

const SAMPLE_RATE = 24000;

// ── UI helpers ────────────────────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);
const callBtn     = $('call-btn');
const statusEl    = $('status');
const stateBadge  = $('state-badge');
const transcriptEl = $('transcript-panel');
const toolLog     = $('tool-log');

const metrics = {
  latency: $('m-latency'),
  turns:   $('m-turns'),
  tools:   $('m-tools'),
  cost:    $('m-cost'),
};

let _turns = 0, _tools = 0, _totalCost = 0;

function setStatus(text, badgeText, badgeClass) {
  statusEl.innerHTML = `${text} <span class="badge ${badgeClass}" id="state-badge">${badgeText}</span>`;
}

function addTranscript(role, text, isPartial = false) {
  // Reuse last partial bubble if still partial
  const existing = transcriptEl.querySelector(`.turn.${role} .bubble.partial`);
  if (isPartial && existing) {
    existing.textContent = text;
    return;
  }
  if (existing) {
    existing.classList.remove('partial');
    existing.textContent = text;
    return;
  }
  const turn = document.createElement('div');
  turn.className = `turn ${role}`;
  turn.innerHTML = `
    <span class="label">${role === 'user' ? 'You' : 'Priya'}</span>
    <div class="bubble${isPartial ? ' partial' : ''}">${text}</div>
  `;
  transcriptEl.appendChild(turn);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function logTool(text, type = 'info') {
  const el = document.createElement('div');
  el.className = `tool-entry ${type}`;
  el.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
  toolLog.appendChild(el);
  toolLog.scrollTop = toolLog.scrollHeight;
}

// ── Call state ────────────────────────────────────────────────────────────────

let ws = null;
let audioCtx = null;
let processorNode = null;
let stream = null;
let callActive = false;
let speechStopTime = null;

// ── Audio context setup ───────────────────────────────────────────────────────

async function startAudio() {
  audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });

  // Chrome requires user gesture; resume here (we're inside a click handler)
  if (audioCtx.state === 'suspended') await audioCtx.resume();

  await audioCtx.audioWorklet.addModule('audio-processor.js');

  stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      sampleRate: SAMPLE_RATE,
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    }
  });

  const source = audioCtx.createMediaStreamSource(stream);
  processorNode = new AudioWorkletNode(audioCtx, 's2s-processor');

  // Mic → AudioWorklet → WebSocket
  processorNode.port.onmessage = (e) => {
    if (e.data.type === 'audio_in' && ws?.readyState === WebSocket.OPEN) {
      ws.send(e.data.buffer);
    }
  };

  source.connect(processorNode);
  processorNode.connect(audioCtx.destination);
}

function stopAudio() {
  stream?.getTracks().forEach(t => t.stop());
  processorNode?.disconnect();
  audioCtx?.close();
  stream = null;
  processorNode = null;
  audioCtx = null;
}

// ── WebSocket ─────────────────────────────────────────────────────────────────

function connectWS() {
  ws = new WebSocket(WS_URL);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    console.log('[ws] connected');
    setStatus('Connected — listening', 'ACTIVE', 'badge-active');
    callBtn.className = 'active';
    callBtn.textContent = '📵';
  };

  ws.onmessage = (e) => {
    if (e.data instanceof ArrayBuffer) {
      // Bot audio
      injectAudio(e.data);
      return;
    }
    try {
      handleServerMsg(JSON.parse(e.data));
    } catch {}
  };

  ws.onerror = (e) => console.error('[ws] error', e);

  ws.onclose = () => {
    callActive = false;
    setStatus('Call ended', 'IDLE', 'badge-idle');
    callBtn.className = 'idle';
    callBtn.textContent = '📞';
    stopAudio();
  };
}

function handleServerMsg(msg) {
  switch (msg.type) {

    case 'session_ready':
      logTool(`Session ready: ${msg.session_id}`, 'info');
      break;

    case 'speech_started':
      setStatus('Listening...', 'LISTENING', 'badge-active');
      speechStopTime = null;
      break;

    case 'speech_stopped':
      speechStopTime = performance.now();
      setStatus('Processing...', 'PROCESSING', 'badge-tool');
      break;

    case 'user_transcript':
      addTranscript('user', msg.text, !msg.final);
      break;

    case 'assistant_transcript':
      addTranscript('agent', msg.text, !msg.final);
      if (msg.final && speechStopTime) {
        const latency = Math.round(performance.now() - speechStopTime);
        metrics.latency.textContent = latency;
        speechStopTime = null;
      }
      break;

    case 'tool_call_started':
      setStatus(`Running tool: ${msg.tool}`, 'TOOL', 'badge-tool');
      logTool(`→ ${msg.tool} (${msg.call_id})`, 'info');
      break;

    case 'tool_call_done':
      _tools++;
      metrics.tools.textContent = _tools;
      logTool(
        `← ${msg.tool} ${msg.latency_ms}ms ${msg.success ? '✓' : '✗'}`,
        msg.success ? 'ok' : 'err'
      );
      setStatus('Speaking...', 'SPEAKING', 'badge-active');
      break;

    case 'turn_completed':
      _turns++;
      _totalCost += msg.cost_usd || 0;
      metrics.turns.textContent = _turns;
      metrics.cost.textContent = `$${_totalCost.toFixed(4)}`;
      setStatus('Listening...', 'ACTIVE', 'badge-active');
      break;

    case 'barge_in':
      setStatus('Interrupted...', 'BARGE-IN', 'badge-barge');
      logTool(`⚡ Barge-in at ${msg.offset_ms}ms`, 'info');
      break;

    case 'escalation':
      setStatus('Escalating to human agent...', 'ESCALATING', 'badge-tool');
      logTool(`🔀 Escalation ticket: ${msg.ticket}`, 'ok');
      break;

    case 'engine_error':
      logTool(`⚠ Engine error [${msg.code}]: ${msg.message}`, 'err');
      break;

    case 'call_ended':
      ws?.close();
      break;

    case 'nudge':
      addTranscript('agent', msg.text);
      break;
  }
}

// ── Audio playback ────────────────────────────────────────────────────────────

function injectAudio(arrayBuffer) {
  if (!processorNode) return;
  processorNode.port.postMessage({ type: 'audio_out', buffer: arrayBuffer }, [arrayBuffer]);
}

// ── Call toggle ───────────────────────────────────────────────────────────────

callBtn.addEventListener('click', async () => {
  if (callActive) {
    // End call
    ws?.send(JSON.stringify({ type: 'end_call' }));
    ws?.close();
    callActive = false;
    return;
  }

  callActive = true;
  callBtn.className = 'loading';
  callBtn.textContent = '⏳';
  setStatus('Connecting...', 'CONNECTING', 'badge-tool');
  transcriptEl.innerHTML = '';
  toolLog.innerHTML = '';
  _turns = 0; _tools = 0; _totalCost = 0;
  metrics.turns.textContent = '0';
  metrics.tools.textContent = '0';
  metrics.cost.textContent = '$0.00';
  metrics.latency.textContent = '—';

  try {
    await startAudio();
    connectWS();
  } catch (err) {
    console.error('start_failed', err);
    setStatus(`Error: ${err.message}`, 'ERROR', 'badge-tool');
    callBtn.className = 'idle';
    callBtn.textContent = '📞';
    callActive = false;
    stopAudio();
  }
});
