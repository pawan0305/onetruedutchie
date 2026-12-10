"""High-accuracy GPU speech-to-text powered by faster-whisper (large-v3-turbo)."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

from .config import ServerConfig

logger = logging.getLogger("dutchie.stt")

# Known Whisper phantom hallucinations emitted on silence/music/noise.
HALLUCINATION_PATTERNS = [
    re.compile(r"^\s*(ondertiteling|ondertitels|vertaald door|subtitles by|transcribed by|amara\.org)", re.I),
    re.compile(r"^\s*(bedankt voor het kijken|abonneer je op|thanks for watching|thank you for watching|please subscribe)\b[\s.!?,]*$", re.I),
    re.compile(r"^\s*(applaus|muziek|gelach|music|applause|laughter|silence)\s*[\[\(\)\]]*$", re.I),
    re.compile(r"^\s*\[.*\]\s*$"),
    re.compile(r"^\s*\(.*\)\s*$"),
    re.compile(r"^\s*\.{2,}\s*$"),
    re.compile(r"^\s*you\s*[.!?]*$", re.I),
]

# Language code normalization from Deepgram-style codes to Whisper ISO-639-1.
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
    if not t:
        return True
    # Strip punctuation-only outputs.
    if not any(ch.isalnum() for ch in t):
        return True
    for pat in HALLUCINATION_PATTERNS:
        if pat.match(t):
            return True
    # Catch runaway word repetitions ("ja ja ja ja ja ja" or "en de en de en de en de").
    words = re.findall(r"\w+", t.lower())
    if len(words) >= 6:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.25:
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


class WhisperEngine:
    """Thread-safe GPU Whisper engine supporting fast interim & accurate final passes."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s",
            cfg.whisper_model,
            cfg.whisper_device,
            cfg.whisper_compute_type,
        )
        t0 = time.perf_counter()
        self.model = WhisperModel(
            cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            download_root=str(cfg.models_dir / "whisper"),
        )
        # Warm up CUDA kernels with 1s of silence so first real utterance is instant.
        dummy = np.zeros(16000, dtype=np.float32)
        list(self.model.transcribe(dummy, beam_size=1, language="en")[0])
        logger.info(
            "Whisper model ready in %.2fs", time.perf_counter() - t0
        )

    def _build_prompt(
        self,
        keywords: List[str],
        prev_context: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        clean_kw = [k.strip() for k in keywords if k.strip()]
        hotwords = ", ".join(clean_kw[:60]) if clean_kw else None
        parts: List[str] = []
        if clean_kw:
            parts.append("Terms: " + ", ".join(clean_kw[:40]) + ".")
        if prev_context:
            ctx = prev_context.strip()[-220:]
            if ctx:
                parts.append(ctx)
        initial_prompt = " ".join(parts) if parts else None
        return initial_prompt, hotwords

    def transcribe_interim(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
    ) -> TranscriptionResult:
        """Low-latency greedy pass for live preview subtitles."""
        t0 = time.perf_counter()
        lang = normalize_whisper_language(source_language)
        initial_prompt, hotwords = self._build_prompt(keywords, prev_context)
        with self._lock:
            segments_iter, info = self.model.transcribe(
                audio,
                language=lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,  # We already run streaming Silero VAD
                word_timestamps=False,
                without_timestamps=True,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                no_speech_threshold=0.65,
                compression_ratio_threshold=2.2,
            )
            texts: List[str] = []
            for seg in segments_iter:
                if seg.no_speech_prob > 0.75:
                    continue
                if seg.avg_logprob < -1.25 and seg.no_speech_prob > 0.45:
                    continue
                texts.append(seg.text.strip())
        full = " ".join(t for t in texts if t).strip()
        if is_hallucination(full):
            full = ""
        return TranscriptionResult(
            text=full,
            language=info.language or (lang or "nl"),
            language_probability=float(info.language_probability or 0.0),
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    def transcribe_final(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
        need_word_timestamps: bool = False,
    ) -> TranscriptionResult:
        """High-accuracy beam-search pass for finalized utterances."""
        t0 = time.perf_counter()
        lang = normalize_whisper_language(source_language)
        initial_prompt, hotwords = self._build_prompt(keywords, prev_context)
        with self._lock:
            segments_iter, info = self.model.transcribe(
                audio,
                language=lang,
                beam_size=self.cfg.whisper_beam_size,
                best_of=self.cfg.whisper_beam_size,
                patience=1.0,
                temperature=[0.0, 0.2],
                condition_on_previous_text=True,
                vad_filter=False,
                word_timestamps=need_word_timestamps,
                without_timestamps=not need_word_timestamps,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                no_speech_threshold=0.60,
                compression_ratio_threshold=2.2,
                log_prob_threshold=-1.0,
                hallucination_silence_threshold=1.5 if need_word_timestamps else None,
            )
            texts: List[str] = []
            words: List[WordTiming] = []
            for seg in segments_iter:
                if seg.no_speech_prob > 0.72:
                    continue
                if seg.avg_logprob < -1.15 and seg.no_speech_prob > 0.40:
                    continue
                t = seg.text.strip()
                if not t or is_hallucination(t):
                    continue
                texts.append(t)
                if need_word_timestamps and seg.words:
                    for w in seg.words:
                        words.append(
                            WordTiming(
                                word=w.word,
                                start=float(w.start),
                                end=float(w.end),
                                probability=float(w.probability),
                            )
                        )
        full = " ".join(texts).strip()
        if is_hallucination(full):
            full = ""
            words = []
        return TranscriptionResult(
            text=full,
            language=info.language or (lang or "nl"),
            language_probability=float(info.language_probability or 0.0),
            words=words,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )
