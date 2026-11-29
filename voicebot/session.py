"""One voice conversation: mic frames in, transcripts + speech + metrics out.

Transport-agnostic: the web server and the offline benchmark both drive this
class through `feed_audio` / `handle_control`, and receive output through the
`send_json` / `send_audio` callbacks.

Turn lifecycle (continuous mode)
    listening --VAD speech--> hearing --silence >= endpoint--> thinking
    thinking --STT, LLM tokens, TTS of first chunk--> speaking
    speaking --client finished playback--> listening
    thinking|speaking --user talks for >= barge_in_min_ms--> barge-in: cancel, hearing

The LLM and TTS run as a producer/consumer pair: as soon as the token stream
contains a speakable chunk (first clause or sentence) it is synthesized and
sent while the model keeps generating the rest.
"""

from __future__ import annotations

import asyncio
import json
import re
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from . import lang as L
from .config import settings
from . import docs as docs_mod
from .docs import ContextDoc
from .llm import Conversation, LLMError
from .stt import STTError
from .tts import SentenceChunker, clean_for_speech
from .vad import FRAME, SAMPLE_RATE, FrameBuffer, SileroVAD

FRAME_MS = FRAME * 1000 / SAMPLE_RATE  # 32 ms

# Languages the small local model transcribes well enough for a live preview.
# Hindi previews from a CPU-sized model are mostly wrong, so Hindi speech shows a
# "listening" bubble and the accurate final transcript only.
PARTIAL_LANGS = {"en"}

# Whisper's classic hallucinations on near-silence / noise.
_HALLUCINATIONS = {
    "", "you", "thank you", "thanks for watching", "thank you for watching",
    "bye", "okay", "uh", "um", "hmm",
}


def _is_noise(text: str) -> bool:
    # \w is Unicode-aware, so Devanagari letters survive.
    norm = re.sub(r"[^\w ]", "", text.lower()).strip()
    return norm in _HALLUCINATIONS or len(norm) < 2


@dataclass
class Engines:
    """Heavy, shared components (loaded once per process)."""

    transcriber: object
    speaker: object
    llm: object
    lid: object | None = None  # restricted language ID (auto mode)
    partial_stt: object | None = None  # live English preview while the user speaks
    docs: list[ContextDoc] = field(default_factory=list)
    docs_version: int = 0  # bumped whenever documents are added or removed
    metrics_log: list[dict] = field(default_factory=list)

    def set_docs(self, docs: list[ContextDoc]) -> None:
        self.docs = docs
        self.docs_version += 1

    def log_metrics(self, m: dict) -> None:
        self.metrics_log.append(m)
        settings.log_dir.mkdir(exist_ok=True)
        with open(settings.log_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(m) + "\n")


@dataclass
class _Chunk:
    text: str
    start_s: float  # offset of this chunk within the turn's reply audio


@dataclass
class _Turn:
    id: int
    chunks: list[_Chunk] = field(default_factory=list)
    audio_s: float = 0.0
    full_text: str = ""
    play_started_at: float | None = None  # server clock, when client reported playback
    heard_seq: int = -1  # highest chunk seq started by browser TTS
    finished: bool = False  # all audio generated and sent
    history_index: int | None = None  # index of this reply in conv.messages


SendJson = Callable[[dict], Awaitable[None]]
SendAudio = Callable[[bytes], Awaitable[None]]


class VoiceSession:
    def __init__(self, engines: Engines, send_json: SendJson, send_audio: SendAudio):
        self.e = engines
        self.send_json = send_json
        self.send_audio = send_audio
        self.clock = time.perf_counter

        self.mode = "continuous"  # or "ptt"
        self.vad = SileroVAD()
        self.framer = FrameBuffer()
        self.conv = Conversation()
        self.last_lang = "en"  # hint for STT when language detection is unsure
        self.lang_pref = "auto"  # or a fixed language code chosen in the UI
        self.tts_mode = settings.tts_provider if settings.tts_provider in ("piper", "browser") else "piper"
        self.scope = "general"  # "general" or "docs" (answer only from documents)
        self.docs_seen = engines.docs_version  # documents the current memory was built on
        self.lang_known = False  # has any turn established a language yet?

        self.preroll: deque[np.ndarray] = deque(
            maxlen=max(1, int(settings.preroll_ms / FRAME_MS))
        )
        self.in_speech = False
        self.speech_frames: list[np.ndarray] = []
        self.speech_run = 0
        self.silence_run = 0
        self.spec_stt: asyncio.Future | None = None  # speculative transcription
        self.spec_len = 0
        self.lid_fut: asyncio.Future | None = None  # language ID started mid-utterance
        # Live (partial) transcript of the utterance in progress.
        self.utt_id = 0
        self.partial_task: asyncio.Future | None = None
        self.partial_frames = 0  # utterance length at the last partial

        self.ptt_active = False
        self.ptt_frames: list[np.ndarray] = []

        self.turn_seq = 0
        self.turn: _Turn | None = None
        self.task: asyncio.Task | None = None
        # True from the moment a reply starts until the client says playback ended.
        self.assistant_active = False

        self._min_speech = max(1, round(settings.min_speech_ms / FRAME_MS))
        self._barge_frames = max(1, round(settings.barge_in_min_ms / FRAME_MS))
        self._endpoint_frames = max(1, round(settings.endpoint_silence_ms / FRAME_MS))
        self._max_frames = int(settings.max_utterance_s * 1000 / FRAME_MS)
        self._lid_frames = max(1, round(settings.lid_start_s * 1000 / FRAME_MS))
        self._spec_frames = (
            max(1, round(settings.speculative_stt_ms / FRAME_MS))
            if 0 < settings.speculative_stt_ms < settings.endpoint_silence_ms else 0
        )

    # ------------------------------------------------------------------ input

    async def start(self) -> None:
        await self.send_json(
            {
                "type": "hello",
                "tts_sample_rate": self.e.speaker.sample_rate,
                "tts_provider": self.tts_mode,
                "llm": getattr(self.e.llm, "model", self.e.llm.name),
                "stt": self.e.transcriber.name,
                "languages": [L.name(c) for c in self.e.speaker.languages],
                "endpoint_ms": settings.endpoint_silence_ms,
                "barge_in_ms": settings.barge_in_min_ms,
                "docs": [d.name for d in self.e.docs],
            }
        )
        await self._state("listening")

    async def feed_audio(self, pcm16: bytes) -> None:
        frames = self.framer.push(pcm16)
        for i, frame in enumerate(frames):
            if self.mode == "ptt":
                if self.ptt_active:
                    self.ptt_frames.append(frame)
                    self._maybe_partial(self.ptt_frames)
                continue
            await self._vad_step(frame)
            if i + 1 < len(frames):
                await asyncio.sleep(0)

    async def handle_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "config":
            mode = msg.get("mode")
            if mode in ("continuous", "ptt") and mode != self.mode:
                self.mode = mode
                self._reset_vad()
            if msg.get("scope") in ("general", "docs") and msg["scope"] != self.scope:
                self.scope = msg["scope"]
                # Each mode starts with a clean memory, so answers given in one
                # mode can't leak into the other.
                await self._clear_memory("mode")
            pref = msg.get("language")
            if pref == "auto" or pref in L.supported():
                self.lang_pref = pref
                if pref != "auto":
                    self.last_lang = pref
            tts_mode = msg.get("tts_mode")
            if tts_mode in ("piper", "browser"):
                self.tts_mode = tts_mode
        elif kind == "ptt_start":
            if self.assistant_active:
                await self._barge_in(reason="ptt")
            self.ptt_active = True
            self.ptt_frames = []
            self._new_utterance()
            await self._state("hearing")
        elif kind == "ptt_end":
            if not self.ptt_active:
                return
            self.ptt_active = False
            frames, self.ptt_frames = self.ptt_frames, []
            if len(frames) * FRAME_MS < 200:
                await self._state("listening")
                return
            await self._end_of_utterance(frames, endpoint_wait_ms=0.0)
        elif kind == "interrupt":
            if self.assistant_active:
                await self._barge_in(reason="manual")
        elif kind == "playback_started":
            if self.turn and msg.get("turn") == self.turn.id:
                self.turn.play_started_at = self.clock()
        elif kind == "playback_chunk":
            if self.turn and msg.get("turn") == self.turn.id:
                try:
                    self.turn.heard_seq = max(self.turn.heard_seq, int(msg.get("seq", -1)))
                except (TypeError, ValueError):
                    pass
        elif kind == "playback_done":
            if self.turn and msg.get("turn") == self.turn.id and self.turn.finished:
                self.assistant_active = False
                if not self.in_speech:
                    await self._state("listening")
        elif kind == "client_metrics":
            for m in reversed(self.e.metrics_log):
                if m.get("session") == id(self) and m.get("turn") == msg.get("turn"):
                    m["client_perceived_ms"] = msg.get("perceived_ms")
                    break
        elif kind == "reset":
            # "Clear chat": forget the conversation and this session's latency stats.
            await self._clear_memory(None)
            self.e.metrics_log[:] = [x for x in self.e.metrics_log if x.get("session") != id(self)]
            await self._state("listening")

    async def _clear_memory(self, reason: str | None) -> None:
        if self.assistant_active:
            await self.send_json({"type": "barge_in", "turn": self.turn.id if self.turn else 0,
                                  "reason": "reset", "detect_ms": 0})
        await self._cancel_reply()
        self.assistant_active = False
        had_memory = bool(self.conv.messages)
        self.conv = Conversation()
        self.docs_seen = self.e.docs_version
        if reason and had_memory:
            await self.send_json({"type": "memory_cleared", "reason": reason})

    async def close(self) -> None:
        await self._cancel_reply()

    # ------------------------------------------------------------- VAD logic

    def _reset_vad(self) -> None:
        self.vad.reset()
        self.in_speech = False
        self.speech_frames = []
        self.speech_run = self.silence_run = 0
        self.preroll.clear()

    async def _vad_step(self, frame: np.ndarray) -> None:
        if not self.in_speech:
            self.preroll.append(frame)
            # Skip Silero ONNX inference on near-digital silence when idle to save CPU on low-vCPU hosts.
            if self.speech_run == 0 and float(np.max(np.abs(frame))) < 0.002:
                return
            p = self.vad(frame)
            # While the assistant is talking, demand stronger, longer evidence so
            # residual echo or a cough doesn't cut it off.
            thr = settings.barge_in_threshold if self.assistant_active else settings.vad_start_threshold
            need = self._barge_frames if self.assistant_active else self._min_speech
            self.speech_run = self.speech_run + 1 if p >= thr else 0
            if self.speech_run >= need:
                self.in_speech = True
                self.speech_frames = list(self.preroll)
                self.silence_run = 0
                self.lid_fut = None
                self._new_utterance()
                if self.assistant_active:
                    await self._barge_in(reason="voice", detect_ms=self.speech_run * FRAME_MS)
                await self._state("hearing")
            return

        p = self.vad(frame)

        self.speech_frames.append(frame)
        if self.silence_run == 0:  # no point refreshing during trailing silence
            self._maybe_partial(self.speech_frames)
        if p < settings.vad_end_threshold:
            self.silence_run += 1
        else:
            self.silence_run = 0
            self.spec_stt = None  # user kept talking: speculative result is stale

        # Identify the language while the user is still talking, so it's ready by the endpoint.
        if (self.lid_fut is None and self.e.lid is not None and self.lang_pref == "auto"
                and len(self.speech_frames) >= self._lid_frames):
            audio = np.concatenate(self.speech_frames).astype(np.float32)
            self.lid_fut = asyncio.ensure_future(asyncio.to_thread(self.e.lid.detect, audio))

        if self._spec_frames and self.silence_run == self._spec_frames and self.spec_stt is None:
            frames = self._trimmed(self.speech_frames, self.silence_run)
            self.spec_len = len(frames)
            audio = np.concatenate(frames).astype(np.float32)
            self.spec_stt = asyncio.ensure_future(self._stt_job(audio, self.lid_fut))

        too_long = len(self.speech_frames) >= self._max_frames
        if self.silence_run >= self._endpoint_frames or too_long:
            frames = self._trimmed(self.speech_frames, self.silence_run)
            wait_ms = self.silence_run * FRAME_MS
            spec = self.spec_stt or asyncio.ensure_future(
                self._stt_job(np.concatenate(frames).astype(np.float32), self.lid_fut))
            self.in_speech = False
            self.speech_frames = []
            self.speech_run = self.silence_run = 0
            self.spec_stt = None
            self.lid_fut = None
            self.preroll.clear()
            await self._end_of_utterance(frames, endpoint_wait_ms=wait_ms, spec_stt=spec)

    async def _stt_job(self, audio: np.ndarray, lid_fut: asyncio.Future | None) -> tuple[str, str | None, dict]:
        """Language choice + transcription. Returns (text, lang, diagnostics)."""
        info: dict = {}
        force = self._forced_lang(len(audio))
        langs = L.supported()
        if (force is None and self.lang_pref == "auto" and len(langs) > 1
                and hasattr(self.e.transcriber, "transcribe_best")):
            # Decode as every supported language in parallel (same wall-clock as one)
            # and let Whisper's confidence decide. Real Hinglish speech often fools a
            # language-ID guess into "English"; the decoder scores don't fall for it.
            priors: dict[str, float] = {}
            if self.lang_known:
                priors[self.last_lang] = 0.05  # mild preference for the current language
            if lid_fut is not None and lid_fut.done() and not lid_fut.cancelled() \
                    and lid_fut.exception() is None:
                ranked = lid_fut.result()  # only if already finished - never wait for it
                info["lid"] = [(c, round(p, 3)) for c, p in ranked[:3]]
                for c, p in ranked:
                    priors[c] = priors.get(c, 0.0) + 0.15 * (p - 0.5)
            text, lang, extra = await asyncio.to_thread(
                self.e.transcriber.transcribe_best, audio, langs, priors)
            info.update(extra, stt_candidates=langs)
            return text, lang, info
        if force is None and self.e.lid is not None and self.lang_pref == "auto":
            # Local-STT fallback: pick the language with the local ID model.
            ranked = await (lid_fut if lid_fut is not None
                            else asyncio.to_thread(self.e.lid.detect, audio))
            short = len(audio) < settings.short_utterance_s * SAMPLE_RATE
            cands = self.e.lid.candidates(
                ranked, self.last_lang if self.lang_known else None, short)
            info = {"lid": [(c, round(p, 3)) for c, p in ranked[:3]], "stt_candidates": cands}
            if len(cands) > 1 and hasattr(self.e.transcriber, "transcribe_best"):
                text, lang, extra = await asyncio.to_thread(
                    self.e.transcriber.transcribe_best, audio, cands)
                info.update(extra)
                return text, lang, info
            force = cands[0]
        text, lang = await asyncio.to_thread(
            self.e.transcriber.transcribe, audio, self.last_lang, force)
        return text, lang, info

    def _forced_lang(self, n_samples: int) -> str | None:
        """Language to pin for STT, or None to auto-detect.

        Whisper's language ID is unreliable on short clips ("Hello" -> German), so
        a short utterance keeps the conversation's current language.
        """
        if self.lang_pref != "auto":
            return self.lang_pref
        if self.e.lid is not None or hasattr(self.e.transcriber, "transcribe_best"):
            return None  # decided in _stt_job (parallel decode / language ID)
        if self.lang_known and n_samples < settings.short_utterance_s * SAMPLE_RATE:
            return self.last_lang
        return None

    # ------------------------------------------------------- live transcript

    def _new_utterance(self) -> None:
        self.utt_id += 1
        self.partial_frames = 0

    def _preview_ok(self) -> bool:
        """Show live text only once we know the speech is English: a CPU-sized
        model turns Hindi into confident-looking nonsense."""
        if self.lang_pref != "auto":
            return self.lang_pref in PARTIAL_LANGS
        f = self.lid_fut
        if f is not None and f.done() and not f.cancelled() and f.exception() is None:
            top, p = f.result()[0]
            return top in PARTIAL_LANGS and p >= 0.7
        return self.lang_known and self.last_lang in PARTIAL_LANGS

    def _maybe_partial(self, frames: list[np.ndarray]) -> None:
        """Every ~0.7 s of new speech, re-transcribe the utterance so far (locally)."""
        if self.e.partial_stt is None:
            return
        n = len(frames)
        if n * FRAME_MS < 500 or (self.partial_task and not self.partial_task.done()):
            return
        if (n - self.partial_frames) * FRAME_MS < settings.partial_interval_ms or not self._preview_ok():
            return
        self.partial_frames = n
        audio = np.concatenate(frames).astype(np.float32)
        self.partial_task = asyncio.ensure_future(self._partial(audio, self.utt_id))

    async def _partial(self, audio: np.ndarray, utt: int) -> None:
        try:
            text = await asyncio.to_thread(self.e.partial_stt.transcribe, audio)
        except Exception:
            return  # a preview is best-effort; the final transcript still comes
        # Drop it if the user already finished (the final transcript wins), a new
        # utterance began meanwhile, or the language turned out not to be English.
        if utt != self.utt_id or not (self.in_speech or self.ptt_active) or _is_noise(text)                 or not self._preview_ok():
            return
        await self.send_json({"type": "partial", "utt": utt, "text": text})

    @staticmethod
    def _trimmed(frames: list[np.ndarray], silence_run: int) -> list[np.ndarray]:
        """Drop trailing silence, keeping ~100 ms of it."""
        trim = max(0, silence_run - 3)
        return frames[: len(frames) - trim] if trim else frames

    # --------------------------------------------------------------- replies

    async def _end_of_utterance(
        self, frames: list[np.ndarray], endpoint_wait_ms: float,
        spec_stt: asyncio.Future | None = None,
    ) -> None:
        await self._cancel_reply()
        audio = np.concatenate(frames).astype(np.float32)
        self.turn_seq += 1
        self.turn = _Turn(id=self.turn_seq)
        self.assistant_active = True
        t0 = self.clock()
        await self.send_json({"type": "speech_end", "turn": self.turn.id})
        self.task = asyncio.create_task(
            self._respond(self.turn, audio, t0, endpoint_wait_ms, spec_stt)
        )
        self.task.add_done_callback(self._report_crash)

    def _report_crash(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is None:
            return
        err = task.exception()
        self.assistant_active = False
        asyncio.ensure_future(self.send_json({"type": "error", "message": f"Pipeline error: {err!r}"}))
        asyncio.ensure_future(self._state("listening"))

    async def _respond(
        self, turn: _Turn, audio: np.ndarray, t0: float, endpoint_wait_ms: float,
        spec_stt: asyncio.Future | None = None,
    ) -> None:
        ms = lambda: round((self.clock() - t0) * 1000, 1)  # noqa: E731
        m: dict = {
            "session": id(self),
            "turn": turn.id,
            "mode": self.mode,
            "llm": getattr(self.e.llm, "model", self.e.llm.name),
            "stt_model": self.e.transcriber.name,
            "user_audio_s": round(len(audio) / SAMPLE_RATE, 2),
            "endpoint_wait_ms": round(endpoint_wait_ms, 1),
            "interrupted": False,
        }
        await self._state("thinking")

        # 1) Speech to text (reuse the speculative run if it covered this audio)
        try:
            m["stt_speculative"] = spec_stt is not None and spec_stt.done()
            if spec_stt is not None:
                text, lang, info = await spec_stt
            else:  # push-to-talk
                text, lang, info = await self._stt_job(audio, None)
            m.update(info)
        except STTError as err:
            self.assistant_active = False
            await self.send_json({"type": "error", "message": str(err)})
            await self._state("listening")
            return
        m["stt_ms"] = ms()  # time added after the endpoint fired
        if _is_noise(text):
            self.assistant_active = False
            await self.send_json({"type": "discarded", "turn": turn.id, "text": text})
            await self._state("listening")
            return
        lang = lang or self.last_lang
        self.last_lang = lang
        self.lang_known = True
        m["lang_mode"] = self.lang_pref
        m["scope"] = self.scope
        m["user_text"] = text
        m["lang"] = lang
        await self.send_json({"type": "user_transcript", "turn": turn.id, "text": text,
                              "lang": lang, "lang_name": L.name(lang)})
        # Documents changed since this conversation's memory was built: in
        # documents mode, forget it so answers from removed files can't resurface.
        if self.e.docs_version != self.docs_seen:
            if self.scope == "docs" and self.conv.messages:
                self.conv = Conversation()
                await self.send_json({"type": "memory_cleared", "reason": "docs"})
            self.docs_seen = self.e.docs_version
        # The language tag steers the reply language; history keeps it so the
        # model sees a consistent format on every turn.
        self.conv.add_user(f"[spoken language: {L.name(lang)}] {text}")
        messages = [dict(x) for x in self.conv.window(settings.max_history_turns)]
        if self.scope == "docs":
            # Large document sets: send only the passages relevant to this question
            # (plus the previous one, for follow-ups like "who owns that?").
            prev = [x["content"] for x in messages[:-1] if x["role"] == "user"][-1:]
            context, trimmed = docs_mod.select(
                self.e.docs, " ".join(prev + [text]), settings.doc_budget_chars)
            m["context_chars"] = sum(len(d.text) for d in context)
            m["context_trimmed"] = trimmed
        else:
            # General mode never sees document contents - only their names, so
            # it can point the user to documents mode.
            context = [ContextDoc(d.name, "") for d in self.e.docs]
            m["context_chars"] = 0

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        parts: list[str] = []

        tts_mode = self.tts_mode
        cancel_tts = threading.Event()

        # 2) LLM tokens -> speakable chunks
        async def produce() -> None:
            chunker = SentenceChunker(first_soft_min=80, soft_min=220) if tts_mode == "browser" else SentenceChunker()
            try:
                async for delta in self.e.llm.stream(messages, context, self.scope):
                    if "llm_ttft_ms" not in m:
                        m["llm_ttft_ms"] = ms()
                    parts.append(delta)
                    await self.send_json({"type": "assistant_delta", "turn": turn.id, "text": delta})
                    for chunk in chunker.push(delta):
                        m.setdefault("first_chunk_ms", ms())
                        await queue.put(chunk)
            except LLMError as err:
                m["error"] = str(err)
                await self.send_json({"type": "error", "message": str(err)})
                msg = " Sorry, I couldn't reach the language model."
                parts.append(msg)
                await self.send_json({"type": "assistant_delta", "turn": turn.id, "text": msg})
                chunker.push(msg)
            tail = chunker.flush()
            if tail:
                m.setdefault("first_chunk_ms", ms())
                await queue.put(tail)
            m["llm_total_ms"] = ms()
            await queue.put(None)

        # 3) Chunks -> speech audio (Piper) or browser speech chunks
        async def consume() -> None:
            seq = 0
            tts_total = 0.0
            while (chunk := await queue.get()) is not None:
                if tts_mode == "browser":
                    clean = clean_for_speech(chunk)
                    if not clean:
                        continue
                    chunk_lang = L.script_lang(clean) or lang
                    if seq == 0:
                        m["tts_first_ms"] = 0.0
                        m["first_audio_ms"] = ms()
                        await self._state("speaking")
                    turn.chunks.append(_Chunk(clean, float(seq)))
                    await self.send_json({
                        "type": "speak_chunk",
                        "turn": turn.id,
                        "seq": seq,
                        "text": clean,
                        "lang": chunk_lang,
                    })
                    seq += 1
                    continue
                ts = self.clock()
                pcm = await asyncio.to_thread(self.e.speaker.synthesize, chunk, lang, cancel_tts)
                tts_total += self.clock() - ts
                if pcm.size == 0:
                    continue
                if seq == 0:
                    m["tts_first_ms"] = round((self.clock() - ts) * 1000, 1)
                    m["first_audio_ms"] = ms()
                    await self._state("speaking")
                turn.chunks.append(_Chunk(chunk, turn.audio_s))
                turn.audio_s += pcm.size / self.e.speaker.sample_rate
                await self.send_audio(struct.pack("<II", turn.id, seq) + pcm.tobytes())
                seq += 1
            m["tts_total_ms"] = round(tts_total * 1000, 1)

        try:
            await asyncio.gather(produce(), consume())
        except asyncio.CancelledError:
            cancel_tts.set()
            m["interrupted"] = True
            spoken = self._heard_text(turn)
            self.conv.add_assistant(spoken, interrupted=True)
            self._finish_metrics(m, turn, parts)
            await self.send_json(
                {"type": "assistant_done", "turn": turn.id, "text": "".join(parts),
                 "spoken": spoken, "interrupted": True}
            )
            await self.send_json({"type": "metrics", **m})
            raise

        turn.full_text = "".join(parts).strip()
        self.conv.add_assistant(turn.full_text)
        turn.history_index = len(self.conv.messages) - 1
        turn.finished = True
        self._finish_metrics(m, turn, parts)
        await self.send_json(
            {"type": "assistant_done", "turn": turn.id, "text": turn.full_text, "interrupted": False}
        )
        await self.send_json({"type": "metrics", **m})
        if not turn.chunks:  # nothing to play
            self.assistant_active = False
            await self._state("listening")

    def _finish_metrics(self, m: dict, turn: _Turn, parts: list[str]) -> None:
        m["reply_chars"] = len("".join(parts))
        m["reply_audio_s"] = round(turn.audio_s, 2)
        if "first_audio_ms" in m:
            # What the user experiences: last word spoken -> first word heard
            # (excluding network + playback buffering, which the client adds).
            m["voice_to_voice_ms"] = round(m["endpoint_wait_ms"] + m["first_audio_ms"], 1)
        if m.get("tts_total_ms") and turn.audio_s:
            m["tts_rtf"] = round(m["tts_total_ms"] / 1000 / turn.audio_s, 3)
        self.e.log_metrics(m)

    def _heard_text(self, turn: _Turn) -> str:
        """Text of the chunks the user had started hearing when they cut in."""
        if turn.heard_seq >= 0:
            return " ".join(c.text for i, c in enumerate(turn.chunks) if i <= turn.heard_seq)
        if turn.play_started_at is None:
            return ""
        elapsed = self.clock() - turn.play_started_at
        return " ".join(c.text for c in turn.chunks if c.start_s <= elapsed)

    async def _barge_in(self, reason: str, detect_ms: float = 0.0) -> None:
        turn = self.turn
        if turn is None:
            return
        await self.send_json(
            {"type": "barge_in", "turn": turn.id, "reason": reason, "detect_ms": round(detect_ms, 1)}
        )
        if self.task and not self.task.done():
            await self._cancel_reply()
        elif turn.finished and turn.history_index is not None:
            # Reply was fully generated but the user cut in during playback:
            # rewrite history so the model knows what was actually heard.
            spoken = self._heard_text(turn)
            if spoken != turn.full_text:
                text = (spoken + " " if spoken else "") + "[interrupted by the user]"
                self.conv.messages[turn.history_index]["content"] = text
            await self.send_json(
                {"type": "assistant_done", "turn": turn.id, "text": turn.full_text,
                 "spoken": spoken, "interrupted": True}
            )
            for m in reversed(self.e.metrics_log):
                if m.get("session") == id(self) and m.get("turn") == turn.id:
                    m["interrupted"] = True
                    break
        self.assistant_active = False

    async def _cancel_reply(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            except Exception:  # already reported
                pass
        self.task = None

    async def _state(self, state: str) -> None:
        await self.send_json({"type": "state", "state": state})


load_context_docs = docs_mod.load_dir
