"""Silero VAD v5 running via onnxruntime on CPU (<0.5 ms per 32ms frame, 0 MiB VRAM)."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

logger = logging.getLogger("dutchie.vad")

SILERO_VAD_URLS = [
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
]

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512  # 32 ms at 16 kHz (required by Silero VAD v5)
CONTEXT_SAMPLES = 64  # Silero v5 prepends 64-sample context


def ensure_silero_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.tmp")
    last_err: Exception | None = None
    for url in SILERO_VAD_URLS:
        try:
            logger.info("Downloading Silero VAD model from %s", url)
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 100_000:
                tmp.replace(path)
                return path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading Silero VAD from %s: %s", url, exc)
    raise RuntimeError(f"Could not download Silero VAD model: {last_err}")


class SileroVadModel:
    """Thread-safe shared ONNX session for Silero VAD v5 (or v4 fallback)."""

    def __init__(self, model_path: Path):
        ensure_silero_model(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = [i.name for i in self.session.get_inputs()]
        self.is_v5 = "state" in input_names
        logger.info("Loaded Silero VAD (%s) from %s", "v5" if self.is_v5 else "v4", model_path)

    def create_stream(self) -> "VadStream":
        return VadStream(self)

    def extract_voiced_audio(
        self,
        audio: np.ndarray,
        threshold: float = 0.45,
    ) -> Tuple[np.ndarray, float]:
        """Return concatenated speech-only samples and total voiced duration in seconds."""
        if audio.size < WINDOW_SAMPLES:
            return np.zeros(0, dtype=np.float32), 0.0
        stream = self.create_stream()
        voiced_chunks: List[np.ndarray] = []
        n_frames = audio.size // WINDOW_SAMPLES
        for i in range(n_frames):
            frame = audio[i * WINDOW_SAMPLES : (i + 1) * WINDOW_SAMPLES]
            prob = stream.process_frame(frame)
            if prob >= threshold:
                voiced_chunks.append(frame)
        if not voiced_chunks:
            return np.zeros(0, dtype=np.float32), 0.0
        voiced = np.concatenate(voiced_chunks)
        return voiced, float(voiced.size) / SAMPLE_RATE


class VadStream:
    """Stateful per-channel streaming VAD processor."""

    def __init__(self, model: SileroVadModel):
        self._model = model
        self.reset()

    def reset(self) -> None:
        if self._model.is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def process_frame(self, frame: np.ndarray) -> float:
        """Process exactly 512 float32 samples at 16 kHz and return speech probability [0, 1]."""
        x = np.asarray(frame, dtype=np.float32).reshape(1, WINDOW_SAMPLES)
        if self._model.is_v5:
            inp = np.concatenate([self._context, x], axis=1)
            out, self._state = self._model.session.run(
                None,
                {"input": inp, "state": self._state, "sr": self._sr},
            )
            self._context = inp[:, -CONTEXT_SAMPLES:]
            return float(out[0][0])
        else:
            out, self._h, self._c = self._model.session.run(
                None,
                {"input": x, "sr": self._sr, "h": self._h, "c": self._c},
            )
            return float(out[0][0])
