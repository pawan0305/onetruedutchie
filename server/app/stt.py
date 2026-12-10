"""High-accuracy GPU speech-to-text running in an isolated on-demand child worker process.

Running faster-whisper inside a spawned child process guarantees that when the user stops
using OneTrueDutchie and the idle watchdog fires, terminating the worker releases 100.0%
of CUDA context + model VRAM (literally 0 MiB in nvidia-smi). When a new meeting starts,
the worker respawns and loads the cached SSD model in ~2–3 seconds.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import re
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .config import ServerConfig

logger = logging.getLogger("dutchie.stt")

HALLUCINATION_PATTERNS = [
    re.compile(r"^\s*(ondertiteling|ondertitels|vertaald door|subtitles by|transcribed by|amara\.org)", re.I),
    re.compile(r"^\s*(bedankt voor het kijken|abonneer je op|thanks for watching|thank you for watching|please subscribe)\b[\s.!?,]*$", re.I),
    re.compile(r"^\s*(applaus|muziek|gelach|music|applause|laughter|silence)\s*[\[\(\)\]]*$", re.I),
    re.compile(r"^\s*\[.*\]\s*$"),
    re.compile(r"^\s*\(.*\)\s*$"),
    re.compile(r"^\s*\.{2,}\s*$"),
    re.compile(r"^\s*you\s*[.!?]*$", re.I),
]

LANG_MAP = {
    "multi": None,
    "auto": None,
    "": None,
    "nl-be": "nl",
    "nl-nl": "nl",
    "en-us": "en",
    "en-gb": "en",
    "pt-br": "pt",
    "zh-cn": "zh",
    "zh-tw": "zh",
}


def normalize_whisper_language(code: Optional[str]) -> Optional[str]:
    if not code:
        return None
    low = code.strip().lower()
    if low in LANG_MAP:
        return LANG_MAP[low]
    if "-" in low:
        return low.split("-", 1)[0]
    return low


def is_hallucination(text: str) -> bool:
    t = text.strip()
    if not t or not any(ch.isalnum() for ch in t):
        return True
    for pat in HALLUCINATION_PATTERNS:
        if pat.match(t):
            return True
    words = re.findall(r"\w+", t.lower())
    if len(words) >= 6:
        if len(set(words)) / len(words) < 0.25:
            return True
    return False


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    words: List[WordTiming] = field(default_factory=list)
    elapsed_ms: int = 0


def _build_prompt(keywords: List[str], prev_context: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    clean_kw = [k.strip() for k in keywords if k.strip()]
    hotwords = ", ".join(clean_kw[:60]) if clean_kw else None
    parts: List[str] = []
    if clean_kw:
        parts.append("Terms: " + ", ".join(clean_kw[:40]) + ".")
    if prev_context:
        ctx = prev_context.strip()[-220:]
        if ctx:
            parts.append(ctx)
    return (" ".join(parts) if parts else None), hotwords


def _whisper_worker_main(conn, model_name: str, device: str, compute_type: str, download_root: str, beam_size: int) -> None:
    """Isolated child process owning the CUDA Whisper model."""
    from faster_whisper import WhisperModel

    try:
        t0 = time.perf_counter()
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
        )
        # Warm CUDA kernels once on 0.5s silence.
        dummy = np.zeros(8000, dtype=np.float32)
        list(model.transcribe(dummy, beam_size=1, language="en")[0])
        conn.send({"ok": True, "load_s": round(time.perf_counter() - t0, 2)})
    except Exception as exc:
        conn.send({"ok": False, "error": str(exc)})
        return

    while True:
        try:
            req = conn.recv()
        except EOFError:
            break
        if req is None or req.get("cmd") == "shutdown":
            break

        t_start = time.perf_counter()
        try:
            cmd = req["cmd"]
            audio = req["audio"]
            lang = normalize_whisper_language(req.get("source_language"))
            initial_prompt, hotwords = _build_prompt(req.get("keywords") or [], req.get("prev_context"))

            if cmd == "interim":
                segments_iter, info = model.transcribe(
                    audio,
                    language=lang,
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    word_timestamps=False,
                    without_timestamps=True,
                    initial_prompt=initial_prompt,
                    hotwords=hotwords,
                    no_speech_threshold=0.65,
                    compression_ratio_threshold=2.2,
                )
                texts = []
                for seg in segments_iter:
                    if seg.no_speech_prob > 0.75:
                        continue
                    if seg.avg_logprob < -1.25 and seg.no_speech_prob > 0.45:
                        continue
                    texts.append(seg.text.strip())
                full = " ".join(t for t in texts if t).strip()
                if is_hallucination(full):
                    full = ""
                conn.send(
                    {
                        "ok": True,
                        "text": full,
                        "language": info.language or (lang or "nl"),
                        "language_probability": float(info.language_probability or 0.0),
                        "words": [],
                        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    }
                )
            else:
                need_wt = bool(req.get("need_word_timestamps", False))
                segments_iter, info = model.transcribe(
                    audio,
                    language=lang,
                    beam_size=beam_size,
                    best_of=beam_size,
                    patience=1.0,
                    temperature=[0.0, 0.2],
                    condition_on_previous_text=True,
                    vad_filter=False,
                    word_timestamps=need_wt,
                    without_timestamps=not need_wt,
                    initial_prompt=initial_prompt,
                    hotwords=hotwords,
                    no_speech_threshold=0.60,
                    compression_ratio_threshold=2.2,
                    log_prob_threshold=-1.0,
                    hallucination_silence_threshold=1.5 if need_wt else None,
                )
                texts = []
                words = []
                for seg in segments_iter:
                    if seg.no_speech_prob > 0.72:
                        continue
                    if seg.avg_logprob < -1.15 and seg.no_speech_prob > 0.40:
                        continue
                    t = seg.text.strip()
                    if not t or is_hallucination(t):
                        continue
                    texts.append(t)
                    if need_wt and seg.words:
                        for w in seg.words:
                            words.append((w.word, float(w.start), float(w.end), float(w.probability)))
                full = " ".join(texts).strip()
                if is_hallucination(full):
                    full = ""
                    words = []
                conn.send(
                    {
                        "ok": True,
                        "text": full,
                        "language": info.language or (lang or "nl"),
                        "language_probability": float(info.language_probability or 0.0),
                        "words": words,
                        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    }
                )
        except Exception as exc:
            conn.send({"ok": False, "error": str(exc)})


class WhisperEngine:
    """Thread-safe on-demand GPU Whisper manager backed by an isolated spawned child process."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._ctx = mp.get_context("spawn")
        self._proc: Optional[mp.Process] = None
        self._conn = None
        self._last_used: float = 0.0
        logger.info(
            "WhisperEngine initialized in 0-VRAM sleeping mode (model=%s, compute=%s)",
            cfg.whisper_model,
            cfg.whisper_compute_type,
        )

    @property
    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def last_used(self) -> float:
        return self._last_used

    def _ensure_loaded_locked(self) -> None:
        self._last_used = time.monotonic()
        if self.is_loaded and self._conn is not None:
            return
        self._shutdown_locked()
        logger.info(
            "Waking GPU Whisper worker (model=%s, device=%s, compute=%s)...",
            self.cfg.whisper_model,
            self.cfg.whisper_device,
            self.cfg.whisper_compute_type,
        )
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_whisper_worker_main,
            args=(
                child_conn,
                self.cfg.whisper_model,
                self.cfg.whisper_device,
                self.cfg.whisper_compute_type,
                str(self.cfg.models_dir / "whisper"),
                self.cfg.whisper_beam_size,
            ),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        if not parent_conn.poll(180.0):
            proc.terminate()
            proc.join(timeout=3)
            raise RuntimeError("Timed out loading Whisper GPU worker")
        ready = parent_conn.recv()
        if not ready.get("ok"):
            proc.terminate()
            proc.join(timeout=3)
            raise RuntimeError(f"Whisper GPU load failed: {ready.get('error')}")
        self._proc = proc
        self._conn = parent_conn
        self._last_used = time.monotonic()
        logger.info("GPU Whisper worker awake in %.2fs", ready.get("load_s", 0.0))

    def _shutdown_locked(self) -> bool:
        was_running = self.is_loaded
        if self._conn is not None:
            try:
                self._conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=2.0)
            self._proc = None
        return was_running

    def ensure_loaded(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()

    def unload(self) -> bool:
        with self._lock:
            unloaded = self._shutdown_locked()
            if unloaded:
                logger.info("Unloaded GPU Whisper worker (idle sleep -> 0 MiB VRAM)")
            return unloaded

    def _call_worker(self, payload: dict) -> TranscriptionResult:
        with self._lock:
            self._ensure_loaded_locked()
            assert self._conn is not None
            try:
                self._conn.send(payload)
                if not self._conn.poll(60.0):
                    raise RuntimeError("Whisper worker timed out")
                resp = self._conn.recv()
            except Exception:
                # Crash recovery: kill dead worker so next call respawns cleanly.
                self._shutdown_locked()
                raise
            self._last_used = time.monotonic()
            if not resp.get("ok"):
                err = str(resp.get("error") or "")
                low = err.lower()
                if "cuda" in low or "out of memory" in low or "cudnn" in low or "cublas" in low:
                    logger.warning("Resetting Whisper worker after CUDA error: %s", err)
                    self._shutdown_locked()
                raise RuntimeError(f"Whisper error: {err}")
        words = [WordTiming(w[0], w[1], w[2], w[3]) for w in resp.get("words") or []]
        return TranscriptionResult(
            text=resp["text"],
            language=resp["language"],
            language_probability=resp["language_probability"],
            words=words,
            elapsed_ms=resp["elapsed_ms"],
        )

    def transcribe_interim(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
    ) -> TranscriptionResult:
        return self._call_worker(
            {
                "cmd": "interim",
                "audio": np.asarray(audio, dtype=np.float32),
                "source_language": source_language,
                "keywords": keywords,
                "prev_context": prev_context,
            }
        )

    def transcribe_final(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
        need_word_timestamps: bool = False,
    ) -> TranscriptionResult:
        return self._call_worker(
            {
                "cmd": "final",
                "audio": np.asarray(audio, dtype=np.float32),
                "source_language": source_language,
                "keywords": keywords,
                "prev_context": prev_context,
                "need_word_timestamps": need_word_timestamps,
            }
        )
