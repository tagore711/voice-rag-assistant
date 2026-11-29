"""Text-to-speech with Piper (local, CPU real-time), one voice per language."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from piper import PiperVoice
from piper.config import PiperConfig, SynthesisConfig

from . import lang as L
from .config import settings

log = logging.getLogger("voicebot")


def _load_piper_voice(path: Path) -> PiperVoice:
    """Load Piper ONNX with single-thread session options to avoid container CPU thrashing."""
    with open(path.with_suffix(".onnx.json"), "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 4
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"], sess_options=opts
    )
    return PiperVoice(config=PiperConfig.from_dict(config_dict), session=session)


class Speaker:
    """Holds a Piper voice per supported language; output is resampled to one rate."""

    def __init__(self, lazy: bool = False):
        self._paths: dict[str, Path] = {}
        self.voices: dict[str, PiperVoice] = {}
        self._rates: dict[str, int] = {}
        for code in L.supported():
            path = settings.voice_dir / L.voice_file(code)
            cfg_path = path.with_suffix(".onnx.json")
            if path.exists() and cfg_path.exists():
                self._paths[code] = path
                with open(cfg_path, "r", encoding="utf-8") as f:
                    self._rates[code] = int(json.load(f).get("audio", {}).get("sample_rate", 22050))
            else:
                log.warning("No Piper voice for %s at %s - that language will use English speech",
                            L.name(code), path.name)
        if not self._paths:
            raise FileNotFoundError(
                f"No Piper voices in {settings.voice_dir}. Run: python -m piper.download_voices "
                "--download-dir models en_US-lessac-medium")
        self.default = "en" if "en" in self._paths else next(iter(self._paths))
        self.sample_rate: int = self._rates[self.default]
        self.syn_config = SynthesisConfig(length_scale=settings.tts_length_scale)
        self._lock = threading.Lock()
        if not lazy:
            for code in self._paths:
                self._get_voice(code)

    def _get_voice(self, code: str) -> PiperVoice:
        if code not in self.voices:
            self.voices[code] = _load_piper_voice(self._paths[code])
        return self.voices[code]

    @property
    def languages(self) -> list[str]:
        return list(self._paths)

    def warmup(self) -> None:
        for code in self._paths:
            self.synthesize("OK.", code)

    def pick(self, text: str, lang: str | None) -> str:
        # The script wins (a Devanagari sentence needs the Hindi voice whatever was
        # detected); Latin-script text uses the turn's language if we have it.
        script = L.script_lang(text)
        if script in self._paths:
            return script
        if lang == "en" and lang in self._paths:
            return lang
        return self.default

    def synthesize(
        self, text: str, lang: str | None = None, cancel_event: threading.Event | None = None
    ) -> np.ndarray:
        """Return int16 mono PCM at self.sample_rate. Blocking."""
        text = clean_for_speech(text)
        if not text or (cancel_event and cancel_event.is_set()):
            return np.zeros(0, dtype=np.int16)
        code = self.pick(text, lang)
        with self._lock:
            if cancel_event and cancel_event.is_set():
                return np.zeros(0, dtype=np.int16)
            voice = self._get_voice(code)
            chunks = []
            for c in voice.synthesize(text, syn_config=self.syn_config):
                if cancel_event and cancel_event.is_set():
                    return np.zeros(0, dtype=np.int16)
                chunks.append(c.audio_int16_array)
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        pcm = np.concatenate(chunks)
        rate = voice.config.sample_rate
        if rate != self.sample_rate:
            n = int(len(pcm) * self.sample_rate / rate)
            pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.int16)
        return pcm


_MD = re.compile(r"[*_`#>|~]+")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BULLET = re.compile(r"^\s*(?:[-•]|\d+[.)])\s+", re.MULTILINE)
_UNICODE_PUNCT = str.maketrans({"\u2011": "-", "\u2010": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def clean_for_speech(text: str) -> str:
    text = text.translate(_UNICODE_PUNCT)
    text = _LINK.sub(r"\1", text)
    text = _BULLET.sub("", text)
    text = _MD.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    """Splits a token stream into speakable chunks as early as is natural.

    The first chunk may break at a comma once it is long enough, so speech can
    start before the model finishes its first full sentence. Handles the Hindi
    danda (।) as a sentence end.
    """

    _END = re.compile(r"([.!?।॥]+[\"')\]]?)(\s+|$)")
    _SOFT = re.compile(r"([,;:—–،])\s+")

    def __init__(self, first_soft_min: int = 40, soft_min: int = 140):
        self.buf = ""
        self.emitted = 0
        self.first_soft_min = first_soft_min
        self.soft_min = soft_min

    def push(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while (chunk := self._take()) is not None:
            out.append(chunk)
        return out

    def _take(self) -> str | None:
        # Hard boundary: sentence end followed by whitespace (not end of buffer,
        # since "3." might be "3.5" once more tokens arrive).
        for m in self._END.finditer(self.buf):
            if m.group(2):
                end = m.end(1)
                if len(self.buf[:end].strip()) >= 4:
                    return self._cut(end, m.end())
        soft_min = self.first_soft_min if self.emitted == 0 else self.soft_min
        if len(self.buf) >= soft_min:
            matches = [m for m in self._SOFT.finditer(self.buf) if m.start() >= 20]
            if matches:
                m = matches[-1]
                return self._cut(m.end(1), m.end())
        return None

    def _cut(self, end: int, resume: int) -> str:
        chunk = self.buf[:end].strip()
        self.buf = self.buf[resume:]
        self.emitted += 1
        return chunk

    def flush(self) -> str | None:
        chunk = self.buf.strip()
        self.buf = ""
        return chunk or None
