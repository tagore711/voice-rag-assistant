"""Runtime configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- STT ---
    # groq = hosted whisper-large-v3-turbo (multilingual, accurate); local = faster-whisper on CPU
    stt_provider: str = _env("STT_PROVIDER", "groq" if os.environ.get("GROQ_API_KEY") else "local")
    groq_stt_model: str = _env("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    whisper_model: str = _env("WHISPER_MODEL", "small")  # multilingual; base.en = English only
    whisper_device: str = _env("WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = _env("WHISPER_COMPUTE_TYPE", "int8")
    whisper_threads: int = int(_env("WHISPER_THREADS", "0"))  # 0 = all cores
    whisper_dir: Path = ROOT / "models" / "whisper"
    # Start transcribing this far into trailing silence; reused if the endpoint
    # confirms without new speech (hides STT time inside the endpoint wait).
    speculative_stt_ms: int = int(_env("SPECULATIVE_STT_MS", "220"))
    # In auto language mode, utterances shorter than this keep the previous language.
    short_utterance_s: float = float(_env("SHORT_UTTERANCE_S", "1.6"))
    # Local Whisper model used only to pick among the supported languages in auto
    # mode ("" disables it and falls back to Groq's own detection).
    # Render free tier has 512 MB RAM, so default these local Whisper models off on Render.
    language_id_model: str = _env("LANGUAGE_ID_MODEL", "" if os.environ.get("RENDER") else "base")
    lid_start_s: float = float(_env("LID_START_S", "1.5"))  # run LID mid-utterance once this much speech is in
    # Live transcript while the user speaks (local model, refreshed this often).
    partials: bool = _env("PARTIALS", "0" if os.environ.get("RENDER") else "1") not in ("0", "false", "no")
    partial_interval_ms: int = int(_env("PARTIAL_INTERVAL_MS", "700"))
    partial_model: str = _env("PARTIAL_MODEL", "base.en")

    # --- VAD (Silero) / endpointing ---
    vad_start_threshold: float = float(_env("VAD_START_THRESHOLD", "0.5"))
    vad_end_threshold: float = float(_env("VAD_END_THRESHOLD", "0.35"))
    endpoint_silence_ms: int = int(_env("ENDPOINT_SILENCE_MS", "550"))
    min_speech_ms: int = int(_env("MIN_SPEECH_MS", "160"))
    barge_in_min_ms: int = int(_env("BARGE_IN_MIN_MS", "300"))
    barge_in_threshold: float = float(_env("BARGE_IN_THRESHOLD", "0.7"))
    preroll_ms: int = int(_env("PREROLL_MS", "300"))
    max_utterance_s: float = float(_env("MAX_UTTERANCE_S", "30"))

    # --- LLM ---
    llm_provider: str = _env("LLM_PROVIDER", "anthropic")  # anthropic | groq | ollama | echo
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_reasoning_effort: str = _env("GROQ_REASONING_EFFORT", "low")
    ollama_model: str = _env("OLLAMA_MODEL", "gemma:2b")
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    claude_model: str = _env("CLAUDE_MODEL", "claude-opus-5-5")
    claude_effort: str = _env("CLAUDE_EFFORT", "low")  # low keeps voice turns snappy
    max_history_turns: int = int(_env("MAX_HISTORY_TURNS", "20"))

    # --- TTS (Piper or browser Web Speech) ---
    # Browser TTS avoids CPU-bound ONNX synthesis on low-vCPU hosts like Render free tier.
    tts_provider: str = _env("TTS_PROVIDER", "browser" if os.environ.get("RENDER") else "piper")
    voice_dir: Path = ROOT / "models"  # per-language voices: see voicebot/lang.py
    tts_length_scale: float = float(_env("TTS_LENGTH_SCALE", "1.0"))

    # Documents larger than this (in total) are sent as relevant excerpts only.
    # ~12k chars ≈ 3k tokens keeps requests inside free-tier per-minute token limits.
    doc_budget_chars: int = int(_env("DOC_BUDGET_CHARS", "12000"))

    # --- Context documents loaded at startup ---
    context_dir: Path = ROOT / _env("CONTEXT_DIR", "sample_data")

    log_dir: Path = ROOT / "logs"
    extra: dict = field(default_factory=dict)


settings = Settings()
