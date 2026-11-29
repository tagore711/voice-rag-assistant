---
title: Voice RAG Assistant
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
---

# Voice Loop: a streaming STT → LLM → TTS voice assistant

Talk to an LLM in your browser: speak, get a spoken answer, and interrupt it mid-sentence.
Speech recognition and synthesis run locally on CPU; the LLM is Claude. Every turn is
instrumented stage by stage, so you can see exactly where the latency goes.

```
Browser mic ──16 kHz PCM / WebSocket──► Silero VAD ─► faster-whisper ─► Claude (streaming)
     ▲                                  (endpointing,   (speculative      │ tokens
     │                                   barge-in)       start)           ▼
     └──────── PCM chunks / WebSocket ◄──────── Piper TTS ◄──── sentence chunker
```

| Stage | Choice | Why |
|---|---|---|
| VAD | Silero v6 (ONNX, bundled with faster-whisper), run per 32 ms frame | ~0.1 ms/frame, streaming, robust to noise |
| STT | faster-whisper `base.en`, int8, CPU | Accurate, no GPU needed |
| LLM | Claude `claude-opus-5-5`, streaming, `effort: low` | Fast first token for conversational turns; transcripts in a cached system prompt |
| TTS | Piper `en_US-lessac-medium` | Local, ~10× faster than real time on CPU |
| UI | FastAPI + WebSocket + plain JS (AudioWorklet capture, scheduled gapless playback) | Full control over streaming and interruption, which Gradio's audio widget doesn't give |

## Languages

It speaks **English and Hindi (हिन्दी)**, and switches per turn. Pick a language in the UI, or leave it on
**Auto**: Groq transcribes every clip as both English and Hindi in parallel and keeps the version Whisper is more
confident in (a local language-ID guess is only a small tie-breaker, because real Hinglish speech often fools it into
"English"). Hindi decodes use a Hinglish prompt, so English words stay in Latin script ("मेरे resume में कौन सी skills हैं?"). The LLM replies in the same language, and each
phrase is spoken by that language's Piper voice. Voices are downloaded into `models/`:

```powershell
cd models
$h="https://huggingface.co/rhasspy/piper-voices/resolve/main"
foreach ($v in "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium") {
  $n = Split-Path $v -Leaf; curl.exe -L -o "$n.onnx" "$h/$v.onnx"; curl.exe -L -o "$n.onnx.json" "$h/$v.onnx.json" }
```

Test a language offline with `python bench.py --llm groq --lang hi` (or `en`).

## Live transcript

Your bubble appears the moment you start talking. For English it fills in live: a small local `base.en` model
re-transcribes the growing clip about every 0.7 s (no API calls, so no rate limits). When you stop, the accurate
Groq transcript replaces it. Hindi speech shows "listening…" instead, because CPU-sized models produce mostly wrong
Hindi previews. Previews start once the language is known (picked in the UI, detected, or from the previous turn).
Turn it off with `PARTIALS=0`.

## Context documents

Upload **PDFs** or text files (`.txt .md .vtt .srt .csv`) by dragging them onto the Documents panel. Text is
extracted from PDFs server-side; scanned (image-only) PDFs have no text and are rejected with a clear message.
If all documents together exceed `DOC_BUDGET_CHARS` (12,000 characters, about 3k tokens, to stay inside Groq's
free-tier limits), only the passages most relevant to each question are sent, ranked with BM25.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m piper.download_voices --download-dir models en_US-lessac-medium
copy .env.example .env        # then put your ANTHROPIC_API_KEY in .env
.venv\Scripts\python server.py
```

Open http://localhost:8000, click **Start microphone**, and ask:

> "What were the three main risks we discussed in last week's architecture review?"

The answer comes from [sample_data/architecture_review_2026-11-17.md](sample_data/architecture_review_2026-11-17.md),
which is loaded at startup. You can upload your own `.txt / .md / .vtt / .srt` transcripts from the sidebar.
Whisper downloads its model (~150 MB) on the first run.

**Groq (free tier):** set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` in `.env`. With `openai/gpt-oss-120b` at low
reasoning effort, the sample question gets a correct answer at about 2.1–3.0 s voice-to-voice on this machine.

**No API key at all?** Use a free local model through [Ollama](https://ollama.com): set `LLM_PROVIDER=ollama` and
`OLLAMA_MODEL=gemma:2b` (or any model from `ollama list`) in `.env`. The server warms the model up at startup.
On this CPU, gemma:2b answers the sample question correctly at about 4–6 s voice-to-voice (Claude is faster and smarter).
To test only the audio pipeline, use `LLM_PROVIDER=echo`. STT, VAD, TTS, barge-in and all metrics still work;
the "LLM" just repeats what you said back to you.

### Using it

- **Continuous mode** (default): just talk. Your turn ends after 550 ms of silence.
- **Push-to-talk**: hold the button or <kbd>Space</kbd>. Pressing it while the assistant talks interrupts it.
- **Barge-in**: talk over the assistant for about 0.3 s and it stops, keeps your words, and answers the new question.
  The part of its reply you never heard is struck through, and the model is told it was interrupted.
  Headphones give the cleanest results. Browser echo cancellation is on, but laptop speakers can still leak into the mic.
- **Interrupt** stops the assistant; **Reset** clears conversation memory.

## Offline benchmark and barge-in demo

```powershell
.venv\Scripts\python bench.py              # uses Claude (needs a key)
.venv\Scripts\python bench.py --llm echo   # fully offline
```

`bench.py` synthesizes the sample question with Piper, then streams it in real time (64 ms packets, like the browser)
into the **same `VoiceSession` code the server uses**. It prints per-stage latency, then runs a barge-in scenario:
it talks over the reply and checks that the interruption fires and that the conversation history is corrected.
It writes `bench_output/results.json`, `user_question.wav` and `assistant_reply.wav`.

Measured on this machine (16-thread CPU, no GPU, `--llm echo`, 3 runs, p50):

| Stage (from the moment end-of-speech is detected) | p50 |
|---|---|
| Endpoint wait (silence before the turn ends) | 544 ms |
| Whisper STT finished (speculative start hides ~330 ms) | 849 ms |
| First speakable phrase ready | 1434 ms* |
| Piper synthesis of the first phrase | 340 ms |
| **First reply audio sent** | **1775 ms*** |
| **Voice-to-voice** (your last word → assistant's first word) | **2.3 s*** |
| TTS real-time factor | 0.1× |
| Barge-in: you start talking → assistant stops | 390 ms (288 ms of it is the VAD confirm window) |

\* With the echo backend. With Claude, add the real time-to-first-token and subtract the echo stub's
~0.6 s of simulated token streaming. Run `bench.py` with a key to get your numbers.

## Latency metrics

Each turn reports these numbers in the UI (waterfall plus session p50/p90), on `GET /api/metrics`, and in `logs/metrics.jsonl`:

| Field | Meaning |
|---|---|
| `endpoint_wait_ms` | Silence the VAD waited for before deciding you'd finished |
| `stt_ms` | Endpoint → transcript ready (`stt_speculative` says whether the early start was reused) |
| `llm_ttft_ms` | Endpoint → first LLM token |
| `first_chunk_ms` | Endpoint → first phrase complete enough to speak |
| `tts_first_ms` | Piper time for that first phrase |
| `first_audio_ms` | Endpoint → first audio bytes sent to the client |
| `voice_to_voice_ms` | `endpoint_wait_ms + first_audio_ms`: user's last word → reply audio leaves the server |
| `client_perceived_ms` | Measured in the browser: end-of-speech event → audio actually playing (adds network + playback buffer) |
| `llm_total_ms`, `tts_total_ms`, `tts_rtf`, `reply_audio_s`, `interrupted` | Totals and outcome |

## How the latency is kept down

1. **Streaming everywhere.** Claude's tokens stream into a sentence chunker. The first chunk may break at a comma once it
   reaches 40 characters, so Piper starts speaking while Claude is still writing. LLM and TTS run as a concurrent
   producer/consumer pair.
2. **Speculative STT.** Transcription starts 220 ms into the trailing silence. If the endpoint (550 ms) confirms with no new
   speech, that result is reused; if you keep talking, it's thrown away. Whisper pads every input to a 30 s window, so its cost
   is fixed per call (~1.0 s for `base.en`, ~0.6 s for `tiny.en` here), and starting it early is the main lever.
3. **Low effort for conversation.** `CLAUDE_EFFORT=low` keeps time-to-first-token small; raise it for harder questions.
4. **Warm models.** Whisper and Piper are loaded and warmed up at startup, never per request.

## Barge-in, in detail

- While the assistant is thinking or speaking, the VAD uses a stricter threshold (0.7, versus 0.5) and requires 300 ms of
  continuous speech. That stops a cough or residual echo from cutting it off.
- When it fires, the server cancels the LLM stream and the TTS work and sends `barge_in`. The browser stops every scheduled
  audio buffer at once and drops any late packets for that turn.
- The browser reports when playback actually started, so the server knows which phrases you had heard. The history sent
  to Claude keeps only that part, with `[interrupted by the user]` appended. The model can then pick up naturally
  without repeating itself.

## Project layout

```
server.py            FastAPI app: /ws audio+control socket, /api/context, /api/metrics, static UI
bench.py             offline latency benchmark + barge-in demo
voicebot/session.py  per-connection state machine: VAD endpointing, barge-in, LLM→TTS pipeline, metrics
voicebot/vad.py      streaming Silero VAD (frame-by-frame, LSTM state carried)
voicebot/stt.py      faster-whisper wrapper
voicebot/llm.py      Claude streaming client, voice system prompt, conversation history, echo backend
voicebot/tts.py      Piper wrapper, markdown stripping, sentence chunker
static/              browser client (index.html, app.js, style.css)
sample_data/         context documents loaded at startup
```

## Configuration

All settings are environment variables (or `.env`); see [.env.example](.env.example). The most useful ones:
`WHISPER_MODEL` (`tiny.en` for speed, `small.en` for accuracy), `ENDPOINT_SILENCE_MS` (lower means snappier
but more likely to cut you off mid-pause), `BARGE_IN_MIN_MS`, `CLAUDE_EFFORT`, `CLAUDE_MODEL`.

## Notes and limits

- Single-user demo. Uploaded context documents are shared by everyone connected to the server.
- The LLM call opts into Anthropic's server-side refusal fallback (`fallbacks: "default"`); if the request is still
  declined, the assistant says so briefly instead of going silent.
- Without a GPU, Whisper is the largest fixed cost. With an NVIDIA GPU, set `WHISPER_DEVICE=cuda` and `WHISPER_COMPUTE_TYPE=float16`.
