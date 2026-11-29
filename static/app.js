// Voice Loop client: mic -> 16 kHz PCM over WebSocket; streamed TTS PCM -> gapless playback.
"use strict";

const $ = (id) => document.getElementById(id);
const STATUS = { offline: "Offline", listening: "Listening", hearing: "Hearing you", thinking: "Thinking", speaking: "Speaking" };
const STAGE = {
  offline: "Tap the microphone to start", idle: "Tap the microphone to start",
  listening: "Listening...", hearing: "Hearing you...", thinking: "Thinking...", speaking: "Speaking...",
};
const STAGE_SUB = {
  offline: "Connecting to the server…", idle: "Hands-free: just talk after you start the mic",
  listening: "Talk any time — I reply when you pause", hearing: "Keep going, I'll answer when you pause",
  thinking: "Transcribing and preparing an answer", speaking: "Talk over me to interrupt",
};
const LANGS = ["auto", "en", "hi", "te"];
const TTS_MODES = ["browser", "piper"];
const HAS_SPEECH_SYNTH = typeof window !== "undefined" && "speechSynthesis" in window;

let ws = null;
let mode = "continuous";
let language = "auto";
try { const s = localStorage.getItem("voiceLoopLang"); if (LANGS.includes(s)) language = s; } catch {}
let scope = "general";
try { if (localStorage.getItem("voiceLoopScope") === "docs") scope = "docs"; } catch {}
let savedTtsMode = null;
try { const t = localStorage.getItem("voiceLoopTts"); if (TTS_MODES.includes(t)) savedTtsMode = t; } catch {}
let ttsMode = savedTtsMode || (HAS_SPEECH_SYNTH ? "browser" : "piper");
let ttsRate = 22050;
let micCtx = null, micStream = null, micNode = null;
let playCtx = null, analyser = null, analyserBuf = null;
let micOn = false;
let serverState = "offline";
let micPeak = 0;
let browserVoices = [];
const activeUtterances = new Set();

function refreshVoices() {
  if (!HAS_SPEECH_SYNTH) return;
  browserVoices = speechSynthesis.getVoices() || [];
}
if (HAS_SPEECH_SYNTH) {
  refreshVoices();
  speechSynthesis.addEventListener("voiceschanged", refreshVoices);
}

// ---- playback bookkeeping --------------------------------------------------
let nextTime = 0;
let sources = [];            // {src, turn}
let flushedThrough = 0;      // ignore audio for turns <= this (interrupted)
const turns = new Map();     // turn -> {speechEndAt, firstAudio, pending, done, el, ...}

function turnInfo(id) {
  if (!turns.has(id)) turns.set(id, { pending: 0, done: false, firstAudio: false });
  return turns.get(id);
}

// ---- WebSocket ---------------------------------------------------------------
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    const cfg = { type: "config", mode, language, scope };
    if (savedTtsMode) cfg.tts_mode = savedTtsMode;
    else if (!HAS_SPEECH_SYNTH) cfg.tts_mode = "piper";
    sendCtl(cfg);
  };
  ws.onclose = () => { setState("offline"); toast("Disconnected — reconnecting…", true); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") onControl(JSON.parse(ev.data));
    else onAudio(ev.data);
  };
}
function sendCtl(msg) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(msg)); }

function onControl(m) {
  switch (m.type) {
    case "hello":
      ttsRate = m.tts_sample_rate;
      if (!savedTtsMode && TTS_MODES.includes(m.tts_provider)) {
        ttsMode = HAS_SPEECH_SYNTH ? m.tts_provider : "piper";
        if (ttsMode !== m.tts_provider) sendCtl({ type: "config", tts_mode: ttsMode });
      }
      if (typeof selectTtsPill === "function") selectTtsPill(ttsMode);
      $("brand").title = `${m.stt} · ${m.llm} · ${ttsMode === "browser" ? "Browser TTS" : "Piper TTS"}`;
      refreshDocs(); break;
    case "state": setState(m.state); break;
    case "speech_end":
      turnInfo(m.turn).speechEndAt = performance.now();
      if (live) live.el.querySelector(".who").textContent = "You · transcribing";
      break;
    case "partial": showPartial(m.utt, m.text); break;
    case "discarded": dropLive(); break;
    case "user_transcript": addUser(m.turn, m.text, m.lang_name); break;
    case "assistant_delta": appendBot(m.turn, m.text); break;
    case "speak_chunk": onSpeakChunk(m); break;
    case "assistant_done": finishBot(m); break;
    case "barge_in": onBargeIn(m); break;
    case "metrics": onMetrics(m); break;
    case "error": toast(m.message, true); if (live && serverState !== "hearing") dropLive(); break;
    case "memory_cleared":
      divider(m.reason === "mode"
        ? `Switched to ${scope === "docs" ? "Documents only" : "General"} — new conversation`
        : "Documents changed — new conversation using only the current files");
      break;
  }
}

// ---- audio out -----------------------------------------------------------------
function ensurePlayCtx() {
  if (!playCtx) {
    playCtx = new AudioContext();
    analyser = playCtx.createAnalyser();
    analyser.fftSize = 512;
    analyserBuf = new Float32Array(analyser.fftSize);
    analyser.connect(playCtx.destination);
  }
  if (playCtx.state === "suspended") playCtx.resume();
}

function schedulePcmChunk(turn, pcm, sampleRate = ttsRate) {
  if (turn <= flushedThrough || !pcm.length) return;
  ensurePlayCtx();
  const f32 = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;
  const ab = playCtx.createBuffer(1, f32.length, sampleRate);
  ab.copyToChannel(f32, 0);
  const src = playCtx.createBufferSource();
  src.buffer = ab;
  src.connect(analyser);
  const startAt = Math.max(playCtx.currentTime + 0.06, nextTime);
  src.start(startAt);
  nextTime = startAt + ab.duration;

  const t = turnInfo(turn);
  t.pending++;
  sources.push({ src, turn });
  src.onended = () => {
    sources = sources.filter((s) => s.src !== src);
    t.pending--;
    maybePlaybackDone(turn);
  };
  if (!t.firstAudio) {
    t.firstAudio = true;
    const delayMs = (startAt - playCtx.currentTime) * 1000;
    if (t.speechEndAt) {
      t.perceived = Math.round(performance.now() + delayMs - t.speechEndAt);
      sendCtl({ type: "client_metrics", turn, perceived_ms: t.perceived });
      if (t.metrics) { renderTurnChip(turn); renderWaterfall(t.metrics, t); }
    }
    setTimeout(() => sendCtl({ type: "playback_started", turn }), Math.max(0, delayMs));
  }
}

function onAudio(buf) {
  const turn = new DataView(buf).getUint32(0, true);
  if (turn <= flushedThrough) return;
  schedulePcmChunk(turn, new Int16Array(buf, 8));
}

let lastSpeechCancelAt = 0;
let ttsFallbackChain = Promise.resolve();

function pickBrowserVoice(lang) {
  if (!browserVoices.length) refreshVoices();
  const target = lang === "te" ? "te" : lang === "hi" ? "hi" : "en";
  const matching = browserVoices.filter((v) => (v.lang || "").toLowerCase().startsWith(target));
  if (!matching.length) return null;
  // Prefer local OS voices (v.localService) so speech starts in <50ms without cloud TTS stalls/drops.
  const local = matching.filter((v) => v.localService);
  const pool = local.length ? local : matching;
  return (
    pool.find((v) => v.default) ||
    pool.find((v) => /natural|david|zira|samantha|ravi|heera|kalpana|shruti|mohan/i.test(v.name)) ||
    pool[0]
  );
}

function fallbackServerTts(m) {
  const t = turnInfo(m.turn);
  t.pending++;
  ttsFallbackChain = ttsFallbackChain.then(async () => {
    try {
      if (m.turn <= flushedThrough) return;
      const r = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: m.text, lang: m.lang }),
      });
      if (!r.ok || m.turn <= flushedThrough) return;
      const rate = Number(r.headers.get("X-Sample-Rate")) || ttsRate;
      const buf = await r.arrayBuffer();
      if (m.turn <= flushedThrough || !buf.byteLength) return;
      sendCtl({ type: "playback_chunk", turn: m.turn, seq: m.seq });
      schedulePcmChunk(m.turn, new Int16Array(buf), rate);
    } catch {
      // Ignore network errors on fallback so playback_done can still settle
    } finally {
      t.pending--;
      maybePlaybackDone(m.turn);
    }
  });
}

function onSpeakChunk(m) {
  if (m.turn <= flushedThrough) return;
  const voice = HAS_SPEECH_SYNTH ? pickBrowserVoice(m.lang) : null;
  // If the browser lacks a voice for a non-English language (common for Telugu on desktop),
  // fall back automatically to Piper TTS for this chunk so it still speaks aloud.
  if (!HAS_SPEECH_SYNTH || (m.lang && m.lang !== "en" && !voice)) {
    fallbackServerTts(m);
    return;
  }
  const t = turnInfo(m.turn);
  t.pending++;
  const u = new SpeechSynthesisUtterance(m.text);
  u.lang = m.lang === "te" ? "te-IN" : m.lang === "hi" ? "hi-IN" : "en-US";
  if (voice) u.voice = voice;

  let settled = false;
  let started = false;
  let watchdog = null;
  const settle = () => {
    if (settled) return;
    settled = true;
    clearTimeout(watchdog);
    activeUtterances.delete(u);
    t.pending--;
    maybePlaybackDone(m.turn);
  };

  // Fallback watchdog in case the browser drops onstart/onend on queued utterances.
  const estMs = Math.max(10000, m.text.length * 200);
  watchdog = setTimeout(() => {
    if (!settled && (!started || !speechSynthesis.speaking)) settle();
  }, estMs);

  u.onstart = () => {
    started = true;
    if (m.turn <= flushedThrough) {
      speechSynthesis.cancel();
      settle();
      return;
    }
    sendCtl({ type: "playback_chunk", turn: m.turn, seq: m.seq });
    if (!t.firstAudio) {
      t.firstAudio = true;
      if (t.speechEndAt) {
        t.perceived = Math.round(performance.now() - t.speechEndAt);
        sendCtl({ type: "client_metrics", turn: m.turn, perceived_ms: t.perceived });
        if (t.metrics) { renderTurnChip(m.turn); renderWaterfall(t.metrics, t); }
      }
      sendCtl({ type: "playback_started", turn: m.turn });
    }
  };
  u.onend = settle;
  u.onerror = settle;
  activeUtterances.add(u);
  const sinceCancel = performance.now() - lastSpeechCancelAt;
  if (sinceCancel < 60) {
    setTimeout(() => {
      if (m.turn > flushedThrough) speechSynthesis.speak(u);
      else settle();
    }, 60 - sinceCancel);
  } else {
    speechSynthesis.speak(u);
  }
}

function maybePlaybackDone(turn) {
  const t = turnInfo(turn);
  if (t.done && t.pending === 0 && turn > flushedThrough) sendCtl({ type: "playback_done", turn });
}

function flushPlayback(turn) {
  flushedThrough = Math.max(flushedThrough, turn);
  for (const s of sources) { try { s.src.onended = null; s.src.stop(); } catch {} }
  sources = [];
  nextTime = 0;
  activeUtterances.clear();
  if (HAS_SPEECH_SYNTH) {
    lastSpeechCancelAt = performance.now();
    try { speechSynthesis.cancel(); } catch {}
  }
}

function onBargeIn(m) {
  flushPlayback(m.turn);
  sys(m.reason === "voice" ? `Interrupted — heard you after ${Math.round(m.detect_ms)} ms` : "Interrupted");
}

// ---- audio in ------------------------------------------------------------------
const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / 16000; this.pos = 0; this.out = []; }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    let peak = 0;
    while (this.pos < ch.length - 1) {          // linear-interpolation resample to 16 kHz
      const i = Math.floor(this.pos), f = this.pos - i;
      const v = ch[i] * (1 - f) + ch[i + 1] * f;
      this.out.push(v); if (Math.abs(v) > peak) peak = Math.abs(v);
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    if (this.pos < 0) this.pos = 0;
    if (this.out.length >= 1024) {
      const pcm = new Int16Array(this.out.length);
      for (let k = 0; k < this.out.length; k++) pcm[k] = Math.max(-1, Math.min(1, this.out[k])) * 32767;
      this.port.postMessage({ pcm: pcm.buffer, peak }, [pcm.buffer]);
      this.out = [];
    }
    return true;
  }
}
registerProcessor("capture", Capture);`;

async function startMic() {
  ensurePlayCtx();
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  try { micCtx = new AudioContext({ sampleRate: 16000 }); } catch { micCtx = new AudioContext(); }
  const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
  await micCtx.audioWorklet.addModule(url);
  const srcNode = micCtx.createMediaStreamSource(micStream);
  micNode = new AudioWorkletNode(micCtx, "capture");
  micNode.port.onmessage = (e) => {
    if (ws && ws.readyState === 1) ws.send(e.data.pcm);
    micPeak = e.data.peak;
  };
  srcNode.connect(micNode);
  micOn = true;
  $("micBtn").classList.add("live");
  $("micBtn").setAttribute("aria-label", "Stop microphone");
  $("pttBtn").hidden = mode !== "ptt";
  updateStage();
}

function stopMic() {
  micOn = false;
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  if (micCtx) micCtx.close();
  micStream = micCtx = micNode = null;
  micPeak = 0;
  $("micBtn").classList.remove("live");
  $("micBtn").setAttribute("aria-label", "Start microphone");
  $("pttBtn").hidden = true;
  updateStage();
}

// ---- orb animation ---------------------------------------------------------------
let level = 0;
function animate() {
  let target = 0;
  if (serverState === "speaking") {
    if (sources.length && analyser) {
      analyser.getFloatTimeDomainData(analyserBuf);
      let s = 0; for (const v of analyserBuf) s += v * v;
      target = Math.min(1, Math.sqrt(s / analyserBuf.length) * 5);
    } else if (activeUtterances.size) {
      const now = performance.now() / 1000;
      target = 0.25 + 0.14 * Math.sin(now * 9.5) + 0.08 * Math.sin(now * 17.3);
    }
  } else if (micOn) {
    target = Math.min(1, micPeak * 2.2);
  }
  level += (target - level) * (target > level ? 0.45 : 0.12);
  $("orbWrap").style.setProperty("--level", level.toFixed(3));
  const wave = document.querySelector(".wave");
  wave.style.setProperty("--level", level.toFixed(3));
  wave.classList.toggle("idle", level < 0.04);
  micPeak *= 0.9;
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

// ---- UI: conversation -------------------------------------------------------------
function clearEmpty() { const e = $("empty"); if (e) e.remove(); }
function scroll() { const l = $("log"); l.scrollTop = l.scrollHeight; }

function bubble(cls, who) {
  clearEmpty();
  const d = document.createElement("div");
  d.className = `msg ${cls}`;
  d.innerHTML = `<div class="who"></div><div class="text"></div>`;
  d.querySelector(".who").textContent = who;
  $("log").appendChild(d);
  scroll();
  return d;
}
// Live transcript: an "in progress" bubble appears as soon as speech is detected,
// fills with rough text while you talk (English), then settles into the final text.
let live = null;  // {el}
function ensureLive() {
  if (!live) live = { el: bubble("user live", "You · listening") };
  return live;
}
function showPartial(utt, text) {
  ensureLive().el.querySelector(".text").textContent = text;
  scroll();
}
function dropLive() { if (live) { live.el.remove(); live = null; } }
function addUser(turn, text, langName) {
  const who = langName ? `You · ${langName}` : "You";
  if (live) {  // settle the live bubble into the final transcript
    const el = live.el;
    live = null;
    el.classList.remove("live");
    el.classList.add("settled");
    el.querySelector(".who").textContent = who;
    el.querySelector(".text").textContent = text;
    // keep it in order: the final transcript belongs after anything shown since
    $("log").appendChild(el);
    scroll();
    return;
  }
  bubble("user", who).querySelector(".text").textContent = text;
}
function appendBot(turn, text) {
  const t = turnInfo(turn);
  if (!t.el) {
    t.el = bubble("bot", "Assistant");
    t.text = "";
    if (scope === "docs") t.el.querySelector(".who").insertAdjacentHTML("beforeend", '<span class="scope-tag">DOCS ONLY</span>');
  }
  t.text += text;
  t.el.querySelector(".text").textContent = t.text;
  scroll();
}
function finishBot(m) {
  const t = turnInfo(m.turn);
  t.done = true;
  if (t.el && m.interrupted) {
    const heard = (m.spoken || "").trim();
    const full = (m.text || "").trim();
    const txt = t.el.querySelector(".text");
    txt.textContent = "";
    const rest = document.createElement("span");
    rest.className = "unheard";
    if (heard && full.startsWith(heard)) {
      txt.append(document.createTextNode(heard + " "));
      rest.textContent = full.slice(heard.length).trim();
    } else {
      rest.textContent = full;
      if (heard) rest.className = "";
    }
    txt.append(rest);
    if (!t.el.querySelector(".badge"))
      t.el.querySelector(".who").insertAdjacentHTML("beforeend", '<span class="badge">INTERRUPTED</span>');
  }
  maybePlaybackDone(m.turn);
}
function divider(text) {
  clearEmpty();
  const d = document.createElement("div");
  d.className = "sys divider";
  const s = document.createElement("span");
  s.textContent = text;
  d.appendChild(s);
  $("log").appendChild(d);
  scroll();
}
function sys(text, err = false) {
  clearEmpty();
  const d = document.createElement("div");
  d.className = "sys" + (err ? " err" : "");
  d.textContent = text;
  $("log").appendChild(d);
  scroll();
}
let toastTimer = null;
function toast(text, err = false) {
  const t = $("toast");
  t.textContent = text;
  t.className = "toast" + (err ? " err" : "");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), err ? 6000 : 3000);
}

function setState(s) {
  if (s === "hearing" && serverState !== "hearing") ensureLive();
  if (s === "listening") dropLive();  // speech that never became a turn
  serverState = s;
  $("status").dataset.state = s;
  $("stopBtn").disabled = !(s === "thinking" || s === "speaking");
  updateStage();
}
function updateStatus() {
  const live = serverState !== "offline";
  $("status").dataset.state = live ? "live" : "offline";
  $("statusText").textContent = live ? "Live" : "Offline";
  const badge = $("modeBadge");
  badge.textContent = !micOn ? "Microphone off" : mode === "ptt" ? "Push-to-talk active" : "Hands-free active";
  badge.classList.toggle("on", micOn);
}
function updateStage() {
  updateStatus();
  const s = serverState === "offline" ? "offline" : micOn || serverState !== "listening" ? serverState : "idle";
  $("orbWrap").dataset.state = s === "idle" ? "offline" : s;
  $("stageLabel").textContent = STAGE[s];
  $("stageSub").textContent = mode === "ptt" && s === "listening" ? "Hold the button or Space while you talk" : STAGE_SUB[s];
}

// ---- UI: metrics --------------------------------------------------------------------
const short = (v) => (v == null ? "—" : v >= 1000 ? (v / 1000).toFixed(2) + "s" : Math.round(v) + "ms");
const fmt = (v) => (v == null ? "—" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms");

function renderTurnChip(turn) {
  const t = turnInfo(turn);
  if (!t.el || !t.metrics) return;
  const m = t.metrics;
  let chip = t.el.querySelector(".chip");
  if (!chip) { chip = document.createElement("div"); chip.className = "chip"; t.el.appendChild(chip); }
  const parts = [`STT: ${short(m.stt_ms)}`, `LLM: ${short(m.llm_ttft_ms)}`, `1st audio: ${short(m.first_audio_ms)}`];
  if (t.perceived != null) parts.push(`Heard after: ${short(t.perceived + (m.endpoint_wait_ms || 0))}`);
  chip.innerHTML = parts.map((p) => `<span>${p}</span>`).join("");
}

function onMetrics(m) {
  const t = turnInfo(m.turn);
  t.metrics = m;
  renderTurnChip(m.turn);
  renderWaterfall(m, t);
  refreshStats();
}

function renderWaterfall(m, t) {
  const ew = m.endpoint_wait_ms || 0;
  const stt = ew + (m.stt_ms || 0);
  const ttft = ew + (m.llm_ttft_ms || m.stt_ms || 0);
  const chunk = ew + (m.first_chunk_ms || 0);
  const audio = ew + (m.first_audio_ms || 0);
  const heard = t.perceived != null ? ew + t.perceived : null;
  const rows = [
    ["End of speech", 0, ew, "--s-endpoint"],
    ["Speech → text", ew, stt, "--s-stt"],
    ["LLM 1st token", stt, ttft, "--s-llm"],
    ["1st phrase", ttft, chunk, "--s-llm"],
    ["Text → speech", chunk, audio, "--s-tts"],
  ];
  if (heard != null) rows.push(["Network", audio, heard, "--s-net"]);
  const total = Math.max(heard || 0, audio, 1);
  $("waterfall").innerHTML = rows.map(([label, a, b, color]) => `
    <div class="wf-row"><span>${label}</span>
      <div class="wf-track"><div class="wf-bar" style="left:${(a / total) * 100}%;width:${Math.max(1, ((b - a) / total) * 100)}%;background:var(${color});color:var(${color})"></div></div>
      <span class="wf-val">${fmt(b - a)}</span></div>`).join("");
  $("v2v").textContent = fmt(heard ?? m.voice_to_voice_ms ?? null);
  $("headline").innerHTML = `
    <div><dt>To 1st audio</dt><dd>${fmt(m.first_audio_ms)}</dd></div>
    <div><dt>LLM total</dt><dd>${fmt(m.llm_total_ms)}</dd></div>
    <div><dt>Language</dt><dd>${m.lang ? m.lang.toUpperCase() : "—"}</dd></div>
    <div><dt>TTS speed</dt><dd>${m.tts_rtf ? (1 / m.tts_rtf).toFixed(0) + "x" : "—"}</dd></div>`;
}

const STAT_ROWS = [
  ["voice_to_voice_ms", "Voice-to-voice"], ["stt_ms", "Speech → text"], ["llm_ttft_ms", "LLM first token"],
  ["first_audio_ms", "First audio sent"],
];
async function refreshStats() {
  try {
    const s = await (await fetch("/api/metrics")).json();
    $("turnCount").textContent = `(${s.turns} turn${s.turns === 1 ? "" : "s"}${s.interrupted ? ` · ${s.interrupted} interrupted` : ""})`;
    const rows = STAT_ROWS.filter(([k]) => s[k]);
    $("statsBody").innerHTML = rows.length
      ? rows.map(([k, label]) => `<tr><td>${label}</td><td>${fmt(s[k].p50)}</td><td>${fmt(s[k].p90)}</td></tr>`).join("")
      : '<tr><td class="hint" colspan="3">No turns yet.</td></tr>';
  } catch {}
}

// ---- documents ---------------------------------------------------------------------
async function refreshDocs() {
  let docs = [];
  try { docs = await (await fetch("/api/context")).json(); } catch { return; }
  const ul = $("docs");
  ul.innerHTML = "";
  $("docCount").textContent = docs.length ? `${docs.length} loaded` : "";
  $("clearDocsBtn").hidden = docs.length === 0;
  docCount = docs.length;
  applyScopeUI();
  for (const d of docs) {
    const ext = (d.name.split(".").pop() || "txt").toLowerCase();
    const li = document.createElement("li");
    li.innerHTML = `<span class="ftype ${ext === "pdf" ? "pdf" : ""}"></span>
      <span class="meta"><b></b><small></small></span><button aria-label="Remove">×</button>`;
    li.querySelector(".ftype").textContent = ext.toUpperCase().slice(0, 4);
    li.querySelector("b").textContent = d.name;
    li.querySelector("b").title = d.name;
    li.querySelector("small").textContent =
      (d.pages ? `${d.pages} page${d.pages === 1 ? "" : "s"} · ` : "") + `${(d.chars / 1000).toFixed(1)}k characters`;
    li.querySelector("button").onclick = async () => {
      await fetch(`/api/context/${encodeURIComponent(d.name)}`, { method: "DELETE" });
      refreshDocs();
    };
    ul.appendChild(li);
  }
}

let pdfjsPromise = null;
function loadPdfJs() {
  if (!pdfjsPromise) {
    pdfjsPromise = import("https://cdn.jsdelivr.net/npm/pdfjs-dist@4/build/pdf.min.mjs").then((lib) => {
      lib.GlobalWorkerOptions.workerSrc = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4/build/pdf.worker.min.mjs";
      return lib;
    });
  }
  return pdfjsPromise;
}

async function extractPdfInBrowser(file) {
  const pdfjs = await loadPdfJs();
  const data = new Uint8Array(await file.arrayBuffer());
  const doc = await pdfjs.getDocument({ data }).promise;
  const pages = [];
  for (let i = 1; i <= doc.numPages; i++) {
    if (i === 1 || i % 20 === 0) toast(`Reading ${file.name} (page ${i}/${doc.numPages})…`);
    const page = await doc.getPage(i);
    const content = await page.getTextContent();
    const text = content.items.map((it) => it.str).join(" ").replace(/\s+/g, " ").trim();
    if (text) pages.push(`[page ${i}]\n${text}`);
  }
  const body = pages.join("\n\n");
  if (body.length < 20) {
    const err = new Error("No selectable text found - this looks like a scanned PDF (images only)");
    err.directToast = true;
    throw err;
  }
  if (body.length > 2_000_000) {
    const err = new Error("Document too large (2 MB text limit)");
    err.directToast = true;
    throw err;
  }
  return { name: file.name, text: body, pages: doc.numPages };
}

async function uploadFiles(files) {
  const drop = $("drop");
  for (const f of files) {
    drop.classList.add("busy");
    toast(`Reading ${f.name}…`);
    try {
      let r = null;
      if (f.name.toLowerCase().endsWith(".pdf")) {
        try {
          const payload = await extractPdfInBrowser(f);
          r = await fetch("/api/context", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
        } catch (pdfErr) {
          if (pdfErr && pdfErr.directToast) {
            toast(`${f.name}: ${pdfErr.message}`, true);
            drop.classList.remove("busy");
            continue;
          }
          // Fallback to server-side PyMuPDF extraction
        }
      }
      if (!r) {
        r = await fetch(`/api/context/upload?name=${encodeURIComponent(f.name)}`, {
          method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: f,
        });
      }
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        toast(`${f.name}: ${err.detail || "upload failed"}`, true);
      } else {
        toast(`Added ${f.name}`);
      }
    } catch { toast(`${f.name}: upload failed`, true); }
    drop.classList.remove("busy");
  }
  refreshDocs();
}
$("fileInput").onchange = (e) => { uploadFiles([...e.target.files]); e.target.value = ""; };
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));

// ---- controls ------------------------------------------------------------------------
$("micBtn").onclick = async () => {
  if (micOn) return stopMic();
  try { await startMic(); }
  catch (err) { toast(`Microphone unavailable: ${err.message}`, true); }
};
$("stopBtn").onclick = () => sendCtl({ type: "interrupt" });
// "Clear chat": stop any reply, wipe the transcript, the assistant's memory and the latency panels.
const EMPTY_HTML = $("log").innerHTML;
function clearChat() {
  sendCtl({ type: "reset" });
  flushPlayback(Math.max(0, ...turns.keys()));
  turns.clear();
  live = null;
  $("log").innerHTML = EMPTY_HTML;
  $("v2v").textContent = "—";
  $("waterfall").innerHTML = '<p class="hint">No turns yet.</p>';
  $("headline").innerHTML = "";
  $("statsBody").innerHTML = '<tr><td class="hint" colspan="3">No turns yet.</td></tr>';
  $("turnCount").textContent = "(0 turns)";
  toast("Chat cleared — the assistant's memory starts fresh");
}
$("resetBtn").onclick = clearChat;
$("clearChatBtn").onclick = clearChat;
$("clearDocsBtn").onclick = async () => {
  await fetch("/api/context", { method: "DELETE" });
  toast("All documents removed");
  refreshDocs();
};

function wirePills(groupId, attr, onPick) {
  const btns = document.querySelectorAll(`#${groupId} .pill`);
  const select = (val) => btns.forEach((b) => {
    const on = b.dataset[attr] === val;
    b.classList.toggle("active", on); b.setAttribute("aria-checked", on);
  });
  btns.forEach((b) => b.onclick = () => { select(b.dataset[attr]); onPick(b.dataset[attr], b.textContent); });
  return select;
}
wirePills("modePills", "mode", (v) => {
  mode = v;
  $("pttBtn").hidden = !(micOn && mode === "ptt");
  $("hint").textContent = mode === "ptt"
    ? "Hold the button or Space while you talk. Pressing it while the assistant speaks interrupts it."
    : "Headphones give the cleanest interruptions.";
  sendCtl({ type: "config", mode, language, scope });
  updateStage();
});
let docCount = 0;
function applyScopeUI() {
  $("scopeNote").hidden = scope !== "docs";
  $("generalNote").hidden = !(scope === "general" && docCount > 0);
}
wirePills("scopePills", "scope", (v) => {
  if (v === scope) return;
  scope = v;
  try { localStorage.setItem("voiceLoopScope", v); } catch {}
  sendCtl({ type: "config", scope });
  applyScopeUI();
  toast(v === "docs" ? "Documents only: answers come only from your uploaded files"
                     : "General: answers from general knowledge; your documents are not used");
})(scope);
applyScopeUI();

wirePills("langPills", "lang", (v, label) => {
  language = v;
  try { localStorage.setItem("voiceLoopLang", v); } catch {}
  sendCtl({ type: "config", language });
  toast(v === "auto" ? "Language: auto-detect (English, Hindi, Telugu)" : `Language set to ${label}`);
})(language);

const selectTtsPill = wirePills("ttsPills", "tts", (v) => {
  if (v === "browser" && !HAS_SPEECH_SYNTH) {
    toast("Browser speech synthesis is not supported here; using Piper", true);
    selectTtsPill("piper");
    return;
  }
  ttsMode = v;
  savedTtsMode = v;
  try { localStorage.setItem("voiceLoopTts", v); } catch {}
  sendCtl({ type: "config", tts_mode: v });
  toast(v === "browser" ? "Voice: Browser speech (fast)" : "Voice: Piper server TTS");
});
selectTtsPill(ttsMode);

let pttDown = false;
function pttStart() {
  if (pttDown || !micOn || mode !== "ptt") return;
  pttDown = true; $("pttBtn").classList.add("down"); sendCtl({ type: "ptt_start" });
}
function pttEnd() {
  if (!pttDown) return;
  pttDown = false; $("pttBtn").classList.remove("down");
  setTimeout(() => sendCtl({ type: "ptt_end" }), 120);  // let the last ~100 ms of audio arrive
}
$("pttBtn").addEventListener("pointerdown", pttStart);
window.addEventListener("pointerup", pttEnd);
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && mode === "ptt" && micOn && !e.repeat && e.target.tagName !== "INPUT") {
    e.preventDefault(); pttStart();
  }
});
window.addEventListener("keyup", (e) => { if (e.code === "Space") pttEnd(); });

connect();
