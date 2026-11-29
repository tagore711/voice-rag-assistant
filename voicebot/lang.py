"""Supported languages: Whisper names, Piper voices, and script detection."""

from __future__ import annotations

import os
import re

# code -> (display name, default Piper voice file)
LANGUAGES: dict[str, tuple[str, str]] = {
    "en": ("English", "en_US-lessac-medium.onnx"),
    "hi": ("Hindi", "hi_IN-priyamvada-medium.onnx"),
    "te": ("Telugu", "te_IN-maya-medium.onnx"),
}

# Whisper's verbose_json reports full lowercase names.
WHISPER_NAME_TO_CODE = {"english": "en", "hindi": "hi", "telugu": "te"}
# Close relatives Whisper often confuses with a supported language.
CONFUSABLE = {"urdu": "hi", "ur": "hi", "marathi": "hi", "mr": "hi", "nepali": "hi", "ne": "hi"}


def supported() -> list[str]:
    raw = os.environ.get("LANGUAGES", ",".join(LANGUAGES))
    return [c.strip() for c in raw.split(",") if c.strip() in LANGUAGES]


def voice_file(code: str) -> str:
    return os.environ.get(f"PIPER_VOICE_{code.upper()}", LANGUAGES[code][1])


def normalize(lang: str | None) -> str | None:
    """Map a Whisper language (name or code) to a supported code, else None."""
    if not lang:
        return None
    lang = lang.lower()
    code = WHISPER_NAME_TO_CODE.get(lang, lang)
    code = CONFUSABLE.get(code, code)
    return code if code in supported() else None


_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_TELUGU = re.compile(r"[\u0C00-\u0C7F]")


def script_lang(text: str) -> str | None:
    """Language implied by the writing system, for scripts that pin one down."""
    if _TELUGU.search(text):
        return "te"
    if _DEVANAGARI.search(text):
        return "hi"
    return None


def name(code: str) -> str:
    return LANGUAGES.get(code, (code,))[0]
