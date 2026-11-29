"""Speech-to-text. Returns (text, language code).

- GroqTranscriber: hosted whisper-large-v3-turbo - accurate, multilingual, ~0.3-0.6 s.
- Transcriber: local faster-whisper (CPU) - offline fallback.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

from . import lang as L
from .config import settings


def _wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class STTError(Exception):
    pass


# Whisper's `prompt` steers style and vocabulary. A Hinglish example keeps English
# words in Latin script ("मेरे resume में कौन सी skills हैं?") instead of mangling or
# translating them, and makes short Hindi phrases come out cleaner.
PROMPTS = {
    "hi": "नमस्ते। आज की मीटिंग में क्या discuss हुआ? India की टीम का captain कौन है? "
          "मुझे document में से बताओ।",
    "te": "నమస్కారం. ఈ రోజు meeting లో ఏం discuss చేశాము? "
          "నాకు document లో ఉన్నది చెప్పండి.",
}


class GroqTranscriber:
    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self):
        if not settings.groq_api_key:
            raise RuntimeError("STT_PROVIDER=groq needs GROQ_API_KEY in .env")
        self.model = settings.groq_stt_model
        self.name = f"groq/{self.model}"

    def warmup(self) -> None:
        pass  # nothing to load; first request opens the connection

    def _request(self, audio: np.ndarray, language: str | None, prompt: str | None = None) -> dict:
        boundary = uuid.uuid4().hex
        fields = {"model": self.model, "response_format": "verbose_json", "temperature": "0"}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        parts = []
        for k, v in fields.items():
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n".encode() + _wav_bytes(audio) + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.URL, data=b"".join(parts), headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Authorization": f"Bearer {settings.groq_api_key}",
            "User-Agent": "voice-loop/1.0",
        })
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:200]
                if e.code == 429:
                    wait = float(e.headers.get("retry-after") or 1.5)
                    if attempt == 0 and wait <= 3:
                        time.sleep(wait)
                        continue
                    raise STTError("Groq speech-to-text rate limit hit (free tier is ~20 requests/min) "
                                   "- wait a moment, or pick your language in the dropdown to use fewer requests") from e
                raise STTError(f"Groq speech-to-text error {e.code}: {detail}") from e
            except OSError as e:
                raise STTError(f"Could not reach Groq speech-to-text ({e})") from e
        raise STTError("Groq speech-to-text failed")

    @staticmethod
    def _confidence(r: dict) -> float:
        """Token-weighted mean log-probability of the decoded text (higher = better fit)."""
        segs = r.get("segments") or []
        if not segs:
            return -99.0
        weights = [max(1, len(s.get("tokens") or [])) for s in segs]
        return sum(s.get("avg_logprob", -99.0) * w for s, w in zip(segs, weights)) / sum(weights)

    def transcribe_best(self, audio: np.ndarray, candidates: list[str],
                        priors: dict[str, float] | None = None) -> tuple[str, str, dict]:
        """Decode pinned to each candidate language in parallel; keep the most confident.

        Whisper's decoder likelihood separates languages far better than any
        language-ID guess: Hindi or Hinglish decoded as English comes out as a
        clumsy translation with a clearly lower score, and vice versa. `priors`
        are small additive nudges (e.g. stick with the previous turn's language).
        """
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(len(candidates)) as pool:
            futures = {c: pool.submit(self._request, audio, c, PROMPTS.get(c)) for c in candidates}
        results, errors = {}, []
        for c, f in futures.items():
            try:
                results[c] = f.result()
            except STTError as e:
                errors.append(e)
        if not results:
            raise errors[0]
        scores = {c: round(self._confidence(r), 3) for c, r in results.items()}
        priors = priors or {}
        best = max(scores, key=lambda c: scores[c] + priors.get(c, 0.0))
        return results[best].get("text", "").strip(), best, {"stt_scores": scores}

    def transcribe(self, audio: np.ndarray, hint: str | None = None,
                   force: str | None = None) -> tuple[str, str | None]:
        """Blocking. `force` pins the language (no detection). `hint` is used if
        auto-detection lands outside the supported set."""
        if force:
            return self._request(audio, force, PROMPTS.get(force)).get("text", "").strip(), force
        r = self._request(audio, None)
        detected = r.get("language")
        code = L.normalize(detected)
        if code is None and r.get("text", "").strip():
            # e.g. Hindi detected as Urdu, or a short clip mis-detected: retry pinned.
            retry = L.CONFUSABLE.get((detected or "").lower()) or hint or "en"
            r = self._request(audio, retry)
            code = retry
        elif code == "hi" and L.script_lang(r.get("text", "")) != "hi":
            # Whisper sometimes writes Hindi in Urdu or Latin script even when it
            # detects the language right; pinning fixes it.
            r = self._request(audio, code)
        return r.get("text", "").strip(), code


class Transcriber:
    """Local faster-whisper. Use a multilingual model (small, medium) for non-English."""

    def __init__(self):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            cpu_threads=settings.whisper_threads or (os.cpu_count() or 4),
            download_root=str(settings.whisper_dir),
        )
        self.english_only = settings.whisper_model.endswith(".en")
        self.name = f"local/{settings.whisper_model}"
        self._lock = threading.Lock()  # CTranslate2 isn't safe across threads

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))

    def _run(self, audio: np.ndarray, language: str | None):
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=1, best_of=1, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
        )
        return " ".join(s.text.strip() for s in segments).strip(), info.language

    def transcribe(self, audio: np.ndarray, hint: str | None = None,
                   force: str | None = None) -> tuple[str, str | None]:
        with self._lock:
            if self.english_only:
                return self._run(audio, "en")[0], "en"
            if force:
                return self._run(audio, force)[0], force
            text, detected = self._run(audio, None)
            code = L.normalize(detected)
            if code is None and text:
                code = L.CONFUSABLE.get(detected) or hint or "en"
                text, _ = self._run(audio, code)
            return text, code


class LanguageID:
    """Spoken-language ID restricted to the supported languages.

    Whisper's own detection picks from ~100 languages and often lands on a
    neighbour (Hindi -> Urdu, a short "Hello" -> German). Taking the argmax over
    only the languages we support is far more reliable.
    """

    def __init__(self, model_name: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model_name, device="cpu", compute_type="int8",
            cpu_threads=settings.whisper_threads or (os.cpu_count() or 4),
            download_root=str(settings.whisper_dir),
        )
        self.name = model_name
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self.detect(np.zeros(16000, dtype=np.float32))

    @staticmethod
    def candidates(ranked: list[tuple[str, float]], last_lang: str | None, short: bool) -> list[str]:
        """Languages worth decoding: one when the ID is clear, two when it isn't."""
        top, p = ranked[0]
        if len(ranked) < 2 or (p >= 0.85 and not short):
            return [top]
        # Unsure (or a short clip): decode as the top two and let Whisper's
        # confidence decide; a short clip's runner-up is the conversation's language.
        second = last_lang if (short and last_lang and last_lang != top) else ranked[1][0]
        return [top, second]

    def detect(self, audio: np.ndarray) -> list[tuple[str, float]]:
        """Blocking. Supported languages ranked by probability (renormalised to sum to 1)."""
        with self._lock:
            _lang, _p, probs = self.model.detect_language(audio[: 30 * 16000])
        allowed = {l: p for l, p in probs if l in L.supported()}
        total = sum(allowed.values()) or 1.0
        return sorted(((l, p / total) for l, p in allowed.items()), key=lambda x: -x[1])


class PartialTranscriber:
    """Rough English transcript of an utterance still in progress (live preview).

    A small English-only local model with its own lock and a few CPU threads, so
    it never waits on, or starves, language ID. No API calls, so no rate limits.
    The accurate final transcript still comes from the main transcriber.
    """

    def __init__(self, model_name: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model_name, device="cpu", compute_type="int8",
            cpu_threads=min(8, os.cpu_count() or 4), download_root=str(settings.whisper_dir),
        )
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        audio = audio[-30 * 16000:]
        with self._lock:
            segments, _ = self.model.transcribe(
                audio, language="en", beam_size=1, best_of=1, temperature=0.0,
                condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
                # Cap output to the clip and block repeats: small models can
                # otherwise loop for seconds on a short clip.
                no_repeat_ngram_size=3, max_new_tokens=int(6 * len(audio) / 16000) + 8,
            )
            return " ".join(s.text.strip() for s in segments).strip()


def make_partial_transcriber() -> PartialTranscriber | None:
    if not settings.partials or "en" not in L.supported():
        return None
    return PartialTranscriber(settings.partial_model)


def make_language_id() -> LanguageID | None:
    if (
        not settings.language_id_model
        or settings.language_id_model.strip().lower() in ("0", "false", "no", "none", "off")
        or L.supported() == ["en"]
    ):
        return None
    return LanguageID(settings.language_id_model)


def make_transcriber():
    if settings.stt_provider == "groq":
        return GroqTranscriber()
    return Transcriber()
