"""Semantic end-of-turn detection using Pipecat Smart Turn v3.2 INT8 ONNX (CPU, 0 MiB VRAM).

Pure acoustic VAD cuts on ~450 ms thinking pauses — devastating for Dutch subordinate
clauses (SOV verb-final syntax), where cutting mid-thought forces the live translator to
guess the verb before it is spoken. Smart Turn v3 (~8 MB INT8, BSD-2-Clause, ungated)
runs only when Silero VAD hits a natural pause and decides in ~12-15 ms on CPU whether
the utterance sounds prosodically/syntactically complete.

Gracefully degrades to acoustic-only VAD if download/runtime fails.
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("dutchie.smart_turn")

SAMPLE_RATE = 16000
WINDOW_SECONDS = 8
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS  # 128,000 samples (left-padded)
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
EXPECTED_FRAMES = 800  # 8s / 0.01s = 800 frames

SMART_TURN_URLS = [
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.1-cpu.onnx",
]


def ensure_smart_turn_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.tmp")
    last_err: Exception | None = None
    for url in SMART_TURN_URLS:
        try:
            logger.info("Downloading Smart Turn v3 ONNX (~8 MB) from %s", url)
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 1_000_000:
                tmp.replace(path)
                return path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading Smart Turn v3 from %s: %s", url, exc)
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
    raise RuntimeError(f"Could not download Smart Turn v3 model: {last_err}")


def _build_whisper_mel_filters(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Slaney-scale triangular mel filterbank matching OpenAI Whisper / WhisperFeatureExtractor."""
    def hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        out = freq / f_sp
        mask = freq >= min_log_hz
        out = np.where(mask, min_log_mel + np.log(np.maximum(freq, 1e-12) / min_log_hz) / logstep, out)
        return out

    def mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        out = f_sp * mel
        mask = mel >= min_log_mel
        out = np.where(mask, min_log_hz * np.exp(logstep * (mel - min_log_mel)), out)
        return out

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    min_mel = hz_to_mel_slaney(np.array(0.0))
    max_mel = hz_to_mel_slaney(np.array(sr / 2.0))
    mel_pts = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _whisper_log_mel(audio: np.ndarray, mel_filters: np.ndarray, hann: np.ndarray) -> np.ndarray:
    """Compute Whisper-exact [1, 80, 800] float32 log-mel spectrogram for an 8s 16 kHz window."""
    if audio.size >= WINDOW_SAMPLES:
        wav = np.asarray(audio[-WINDOW_SAMPLES:], dtype=np.float32)
    else:
        wav = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        if audio.size > 0:
            wav[-audio.size :] = np.asarray(audio, dtype=np.float32)

    # Whisper peak normalization per Smart Turn v3 preprocessing (do_normalize=True -> zero-mean/unit-std)
    mean = float(np.mean(wav))
    std = float(np.std(wav))
    if std > 1e-6:
        # Only normalize non-padded speech region to preserve silence floor semantics.
        if audio.size > 0 and audio.size < WINDOW_SAMPLES:
            seg = wav[-audio.size :]
            s_std = float(np.std(seg))
            if s_std > 1e-6:
                wav[-audio.size :] = (seg - float(np.mean(seg))) / s_std
        else:
            wav = (wav - mean) / std

    # Reflect-pad by N_FFT // 2 matching torch.stft(center=True)
    pad = N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    # Build strided frames: (n_frames, N_FFT)
    n_frames = 1 + (padded.size - N_FFT) // HOP_LENGTH
    shape = (n_frames, N_FFT)
    strides = (padded.strides[0] * HOP_LENGTH, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    windowed = frames * hann[None, :]
    spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
    # Match Whisper: drop final frame -> EXPECTED_FRAMES
    mag_sq = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mag_sq = mag_sq[:EXPECTED_FRAMES, :]
    if mag_sq.shape[0] < EXPECTED_FRAMES:
        mag_sq = np.pad(mag_sq, ((0, EXPECTED_FRAMES - mag_sq.shape[0]), (0, 0)), mode="constant")

    mel_spec = mel_filters @ mag_sq.T  # (80, 800)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)


class SmartTurnV3:
    """Thread-safe CPU ONNX semantic end-of-turn detector (0 MiB VRAM)."""

    def __init__(self, model_path: Path, enabled: bool = True, intra_threads: int = 2):
        self.model_path = model_path
        self.enabled = bool(enabled)
        self.intra_threads = max(1, int(intra_threads))
        self._session = None
        self._input_name = "input_features"
        self._lock = threading.Lock()
        self._load_failed = False
        self._mel_filters: Optional[np.ndarray] = None
        self._hann: Optional[np.ndarray] = None
        self._fw_extractor = None

        if self.enabled:
            self._try_load()

    @property
    def available(self) -> bool:
        return self._session is not None

    def _try_load(self) -> None:
        if self._session is not None or self._load_failed:
            return
        try:
            import onnxruntime as ort

            ensure_smart_turn_model(self.model_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = sess.get_inputs()[0].name
            self._mel_filters = _build_whisper_mel_filters()
            # Periodic Hann window matching torch.hann_window(N_FFT)
            self._hann = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
            # Prefer faster-whisper's bundled FeatureExtractor when available for exact parity.
            try:
                from faster_whisper.feature_extractor import FeatureExtractor

                self._fw_extractor = FeatureExtractor(
                    feature_size=N_MELS,
                    sampling_rate=SAMPLE_RATE,
                    hop_length=HOP_LENGTH,
                    chunk_length=WINDOW_SECONDS,
                    n_fft=N_FFT,
                )
            except Exception:
                self._fw_extractor = None
            self._session = sess
            logger.info(
                "Loaded Smart Turn v3 ONNX (%s, input=%s, fw_fe=%s, 0 MiB VRAM)",
                self.model_path.name,
                self._input_name,
                self._fw_extractor is not None,
            )
        except Exception as exc:
            self._load_failed = True
            logger.warning("Smart Turn v3 unavailable; falling back to acoustic VAD: %s", exc)

    def _extract_features(self, audio: np.ndarray) -> np.ndarray:
        if self._fw_extractor is not None:
            wav = np.asarray(audio, dtype=np.float32)
            if wav.size >= WINDOW_SAMPLES:
                wav = wav[-WINDOW_SAMPLES:]
            else:
                padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
                if wav.size > 0:
                    std = float(np.std(wav))
                    norm = (wav - float(np.mean(wav))) / std if std > 1e-6 else wav
                    padded[-wav.size :] = norm
                wav = padded
            feats = self._fw_extractor(wav, padding=0)
            if feats.shape[1] > EXPECTED_FRAMES:
                feats = feats[:, -EXPECTED_FRAMES:]
            elif feats.shape[1] < EXPECTED_FRAMES:
                feats = np.pad(feats, ((0, 0), (EXPECTED_FRAMES - feats.shape[1], 0)), mode="constant")
            return feats[np.newaxis, :, :].astype(np.float32)

        assert self._mel_filters is not None and self._hann is not None
        return _whisper_log_mel(audio, self._mel_filters, self._hann)

    def predict_complete_prob(self, audio: np.ndarray) -> Optional[float]:
        """Return probability [0.0..1.0] that the speaker finished their turn, or None if disabled."""
        if not self.enabled or self._session is None:
            return None
        if audio.size < 3200:  # < 200ms -> too short to judge prosody
            return 1.0
        try:
            feats = self._extract_features(audio)
            with self._lock:
                out = self._session.run(None, {self._input_name: feats})[0]
            val = float(np.asarray(out).reshape(-1)[0])
            # Handle graphs outputting raw logits vs fused sigmoid probabilities.
            if val < 0.0 or val > 1.0:
                val = 1.0 / (1.0 + float(np.exp(-np.clip(val, -20.0, 20.0))))
            return max(0.0, min(1.0, val))
        except Exception as exc:
            logger.debug("Smart Turn v3 inference skipped: %s", exc)
            return None

    def is_turn_complete(self, audio: np.ndarray, threshold: float = 0.50) -> tuple[bool, Optional[float]]:
        prob = self.predict_complete_prob(audio)
        if prob is None:
            return True, None
        return prob >= threshold, prob
