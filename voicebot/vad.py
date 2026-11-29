"""Streaming Silero VAD.

Uses the Silero v6 ONNX model that ships inside faster-whisper, run one
32 ms frame (512 samples @ 16 kHz) at a time with the LSTM state carried
between calls, so speech probability is available with ~1 frame of delay.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
FRAME = 512  # samples per VAD step (32 ms)
CONTEXT = 64  # samples of left context the model expects


def _default_model_path() -> Path:
    spec = importlib.util.find_spec("faster_whisper")
    if spec and spec.submodule_search_locations:
        return Path(spec.submodule_search_locations[0]) / "assets" / "silero_vad_v6.onnx"
    import faster_whisper

    return Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"


class SileroVAD:
    """Stateful, frame-by-frame speech probability."""

    _session: ort.InferenceSession | None = None

    def __init__(self, model_path: Path | None = None):
        if SileroVAD._session is None:
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 4
            SileroVAD._session = ort.InferenceSession(
                str(model_path or _default_model_path()),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
        self.session = SileroVAD._session
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """frame: float32 array of exactly FRAME samples in [-1, 1]."""
        x = np.concatenate([self.context, frame]).astype(np.float32)[None, :]
        prob, self.h, self.c = self.session.run(
            None, {"input": x, "h": self.h, "c": self.c}
        )
        self.context = frame[-CONTEXT:].astype(np.float32)
        return float(np.asarray(prob).reshape(-1)[0])


class FrameBuffer:
    """Re-chunks arbitrary-length int16 PCM into fixed VAD frames."""

    def __init__(self):
        self._buf = np.zeros(0, dtype=np.float32)

    def push(self, pcm16: bytes) -> list[np.ndarray]:
        samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, samples])
        n = len(self._buf) // FRAME
        frames = [self._buf[i * FRAME : (i + 1) * FRAME] for i in range(n)]
        self._buf = self._buf[n * FRAME :]
        return frames
