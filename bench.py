"""Offline end-to-end benchmark + barge-in demo, no microphone needed.

Synthesizes the user's spoken question with Piper, streams it into the exact
same VoiceSession the web UI uses (in real time, 64 ms packets), and records
transcripts, reply audio and per-stage latency.

    python bench.py                    # 3 latency runs + barge-in demo
    python bench.py --runs 5 --llm echo
    python bench.py --question "Who owns the migration risk?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import struct
import time
import wave
from pathlib import Path

import numpy as np

QUESTIONS = {
    "en": "What were the three main risks we discussed in last week's architecture review?",
    "hi": "पिछले हफ्ते के आर्किटेक्चर रिव्यू में हमने किन तीन मुख्य जोखिमों पर चर्चा की थी?",
}
DEFAULT_Q = QUESTIONS["en"]
INTERRUPT = "Wait, sorry, stop. Just tell me who owns the second one."
PACKET = 1024  # samples @ 16 kHz = 64 ms, same as the browser client


def to_16k(pcm: np.ndarray, rate: int) -> np.ndarray:
    x = pcm.astype(np.float32)
    n = int(len(x) * 16000 / rate)
    out = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return out.astype(np.int16)


class FakeClient:
    """Plays the role of the browser: collects events and audio."""

    def __init__(self):
        self.events: list[dict] = []
        self.audio: dict[int, list[np.ndarray]] = {}
        self.flushed = 0
        self.session = None
        self.first_audio = asyncio.Event()
        self.done: dict[int, asyncio.Event] = {}

    def done_event(self, turn: int) -> asyncio.Event:
        return self.done.setdefault(turn, asyncio.Event())

    async def send_json(self, m: dict):
        self.events.append({**m, "_t": time.perf_counter()})
        if m["type"] == "barge_in":
            self.flushed = max(self.flushed, m["turn"])
        if m["type"] == "assistant_done":
            self.done_event(m["turn"]).set()
            # Pretend playback finished instantly so the session returns to listening.
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.ensure_future(
                    self.session.handle_control({"type": "playback_done", "turn": m["turn"]})))
        if m["type"] == "discarded":
            self.done_event(m["turn"]).set()

    async def send_audio(self, data: bytes):
        turn, _seq = struct.unpack("<II", data[:8])
        if turn <= self.flushed:
            return
        if turn not in self.audio:
            # The browser reports when playback actually starts.
            await self.session.handle_control({"type": "playback_started", "turn": turn})
        self.audio.setdefault(turn, []).append(np.frombuffer(data[8:], dtype=np.int16))
        self.first_audio.set()


async def stream_pcm(session, pcm16: np.ndarray, realtime: bool = True):
    for i in range(0, len(pcm16), PACKET):
        await session.feed_audio(pcm16[i : i + PACKET].tobytes())
        if realtime:
            await asyncio.sleep(PACKET / 16000)


def silence(seconds: float) -> np.ndarray:
    # A touch of noise so it isn't digital silence.
    return (np.random.randn(int(16000 * seconds)) * 30).astype(np.int16)


def save_wav(path: Path, pcm: np.ndarray, rate: int):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype(np.int16).tobytes())


def last(client: FakeClient, kind: str, turn: int | None = None) -> dict | None:
    for e in reversed(client.events):
        if e["type"] == kind and (turn is None or e.get("turn") == turn):
            return e
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--llm", choices=["anthropic", "groq", "ollama", "echo"], default=None)
    ap.add_argument("--lang", choices=list(QUESTIONS), default="en",
                    help="language of the spoken question (uses that language's Piper voice)")
    ap.add_argument("--question", default=None)
    ap.add_argument("--pin", action="store_true", help="select the language instead of auto-detect")
    ap.add_argument("--no-barge-in", action="store_true")
    args = ap.parse_args()
    if args.llm:
        os.environ["LLM_PROVIDER"] = args.llm

    from server import load_engines  # noqa: E402  (reads env at import)
    from voicebot.config import settings
    from voicebot.session import VoiceSession

    out = Path(__file__).parent / "bench_output"
    out.mkdir(exist_ok=True)

    print("Loading models...")
    engines = load_engines()
    rate = engines.speaker.sample_rate
    args.question = args.question or QUESTIONS[args.lang]
    q_pcm = to_16k(engines.speaker.synthesize(args.question, args.lang), rate)
    save_wav(out / "user_question.wav", q_pcm, 16000)
    print(f"LLM backend: {getattr(engines.llm, 'model', engines.llm.name)}")
    print(f'Question ({len(q_pcm)/16000:.1f}s of synthetic speech): "{args.question}"\n')

    # ---- latency runs -------------------------------------------------------
    rows = []
    for run in range(1, args.runs + 1):
        client = FakeClient()
        session = VoiceSession(engines, client.send_json, client.send_audio)
        client.session = session
        await session.start()
        if args.pin:
            await session.handle_control({"type": "config", "language": args.lang})
        await stream_pcm(session, silence(0.4))
        t_speech = time.perf_counter()
        await stream_pcm(session, q_pcm)
        # Keep feeding silence until the reply is done (like a live mic would).
        feeder = asyncio.create_task(stream_pcm(session, silence(60)))
        await asyncio.wait_for(client.done_event(1).wait(), timeout=120)
        feeder.cancel()
        await session.close()

        m = last(client, "metrics", 1) or {}
        heard = last(client, "user_transcript", 1)
        reply = last(client, "assistant_done", 1)
        rows.append(m)
        if run == 1:
            partials = [e for e in client.events if e["type"] == "partial"]
            print(f"  Live transcript ({len(partials)} updates while speaking):")
            for e in partials:
                print(f"    +{e['_t'] - t_speech:5.2f}s  {e['text']}")
            print(f"  STT heard : {heard['text'] if heard else '(nothing)'}"
                  f"  [detected: {heard.get('lang_name') if heard else '-'}]")
            print(f"  Reply     : {reply['text'] if reply else '(none)'}\n")
            if 1 in client.audio:
                save_wav(out / "assistant_reply.wav", np.concatenate(client.audio[1]), rate)
        print(f"  run {run}: " + "  ".join(
            f"{k.replace('_ms', '')}={m.get(k)}" for k in
            ("endpoint_wait_ms", "stt_ms", "llm_ttft_ms", "first_chunk_ms",
             "tts_first_ms", "first_audio_ms", "voice_to_voice_ms")))

    keys = ["endpoint_wait_ms", "stt_ms", "llm_ttft_ms", "first_chunk_ms", "tts_first_ms",
            "first_audio_ms", "voice_to_voice_ms", "llm_total_ms", "tts_rtf"]
    print("\nLatency (ms; stage times measured from end-of-speech detection)")
    print(f"  {'stage':<20}{'p50':>10}{'min':>10}{'max':>10}")
    summary = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            summary[k] = {"p50": statistics.median(vals), "min": min(vals), "max": max(vals)}
            print(f"  {k:<20}{statistics.median(vals):>10.1f}{min(vals):>10.1f}{max(vals):>10.1f}")

    # ---- barge-in demo ------------------------------------------------------
    barge = None
    if not args.no_barge_in:
        print("\nBarge-in demo: interrupting the assistant as soon as it starts talking...")
        client = FakeClient()
        session = VoiceSession(engines, client.send_json, client.send_audio)
        client.session = session
        await session.start()
        # During the interrupt test playback must not end instantly, so disable
        # the fake "playback finished" for turn 1.
        orig = client.send_json

        async def send_json_hold(m):
            if m["type"] == "assistant_done" and m["turn"] == 1:
                client.events.append({**m, "_t": time.perf_counter()})
                client.done_event(1).set()
                return
            await orig(m)
        client.send_json = send_json_hold
        session.send_json = send_json_hold

        i_pcm = to_16k(engines.speaker.synthesize(INTERRUPT), rate)
        await stream_pcm(session, silence(0.3))
        await stream_pcm(session, q_pcm)
        feeder = asyncio.create_task(stream_pcm(session, silence(60)))
        await asyncio.wait_for(client.first_audio.wait(), timeout=120)
        await asyncio.sleep(0.8)  # let ~0.8 s of the reply "play"
        feeder.cancel()
        t_speak = time.perf_counter()
        await stream_pcm(session, i_pcm)
        feeder = asyncio.create_task(stream_pcm(session, silence(60)))
        await asyncio.wait_for(client.done_event(2).wait(), timeout=120)
        feeder.cancel()
        await session.close()

        b = last(client, "barge_in")
        d1 = last(client, "assistant_done", 1)
        d2 = last(client, "assistant_done", 2)
        u2 = last(client, "user_transcript", 2)
        if b:
            print(f"  barge-in fired {1000*(b['_t']-t_speak):.0f} ms after the user started talking "
                  f"(VAD confirm window {b['detect_ms']} ms)")
            print(f"  turn 1 interrupted={d1 and d1['interrupted']}; heard so far: "
                  f"\"{(d1 or {}).get('spoken', '')}\"")
            print(f"  user then said: \"{u2['text'] if u2 else ''}\"")
            print(f"  new reply: \"{d2['text'] if d2 else ''}\"")
            print("  history sent to the LLM for the new turn:")
            for msg in session.conv.messages:
                print(f"    {msg['role']:>9}: {msg['content'][:110]}")
            barge = {"latency_ms": round(1000 * (b["_t"] - t_speak)), "detect_window_ms": b["detect_ms"],
                     "heard_before_interrupt": (d1 or {}).get("spoken"), "followup": u2 and u2["text"],
                     "followup_reply": d2 and d2["text"]}
        else:
            print("  barge-in did NOT fire")

    clean = [{k: v for k, v in r.items() if k not in ("type", "session")} for r in rows]
    (out / "results.json").write_text(json.dumps(
        {"runs": clean, "summary": summary, "barge_in": barge}, indent=2), encoding="utf-8")
    print(f"\nSaved {out / 'results.json'}, user_question.wav, assistant_reply.wav")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    asyncio.run(main())
