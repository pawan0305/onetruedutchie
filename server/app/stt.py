"""Multi-model speech-to-text engine running in an isolated on-demand child worker process.

Supports curated presets across two lightweight backends (zero PyTorch/NeMo bloat):
  - `faster-whisper-cuda` (CTranslate2 int8_float16 on NVIDIA GPU)
  - `onnx-cpu` (`onnx-asr` Parakeet TDT 0.6B v3 INT8 on AVX-512 CPU -> 0 MiB VRAM!)

Running EVERY STT backend inside a spawned child process guarantees that when the user stops
a meeting, switches presets, or the idle watchdog fires, terminating the worker releases
100.0% of GPU CUDA context + VRAM (0 MiB in nvidia-smi) AND 100% of ONNX model RAM.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    STT_PRESET_ORDER,
    STT_PRESETS,
    ServerConfig,
    SttPreset,
    get_stt_preset,
    is_preset_cached,
    normalize_allowed_languages,
    resolve_stt_preset_id,
)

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

# Parakeet TDT 0.6B v3 covers 25 European languages; restrict Lingua to those so
# short Dutch/English/EU utterances classify in <0.5 ms with high precision.
_PARAKEET_LINGUA_NAMES = [
    "DUTCH",
    "ENGLISH",
    "GERMAN",
    "FRENCH",
    "SPANISH",
    "ITALIAN",
    "PORTUGUESE",
    "POLISH",
    "SWEDISH",
    "DANISH",
    "FINNISH",
    "CZECH",
    "SLOVAK",
    "ROMANIAN",
    "HUNGARIAN",
    "BULGARIAN",
    "CROATIAN",
    "SLOVENE",
    "LITHUANIAN",
    "LATVIAN",
    "ESTONIAN",
    "GREEK",
    "UKRAINIAN",
    "RUSSIAN",
]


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
    avg_logprob: Optional[float] = None
    confidence_source: str = "segment_only"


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


def _tokens_to_words(
    tokens: List[str],
    timestamps: List[float],
    audio_dur_s: float,
    logprobs: Optional[List[float]] = None,
) -> List[Tuple[str, float, float, float]]:
    """Merge SentencePiece/BPE subword tokens + start timestamps + real logprobs into word timings.

    Uses `min(exp(tok_logprob))` across each word's subwords so a single mangled syllable inside
    a proper noun or acronym immediately surfaces as low confidence.
    """
    if not tokens or not timestamps or len(tokens) != len(timestamps):
        return []
    has_lp = logprobs is not None and len(logprobs) == len(tokens)
    words: List[Tuple[str, float, float, float]] = []
    cur_text = ""
    cur_start = float(timestamps[0])
    cur_probs: List[float] = []

    def _word_prob() -> float:
        if not has_lp or not cur_probs:
            return 0.95
        return round(max(0.0, min(1.0, min(cur_probs))), 3)

    for idx, (tok, ts) in enumerate(zip(tokens, timestamps)):
        piece = str(tok).replace("▁", " ")
        t_val = float(ts)
        tok_p = math.exp(max(-15.0, float(logprobs[idx]))) if has_lp and logprobs is not None else 0.95
        if not piece:
            continue
        starts_word = piece.startswith(" ")
        if starts_word and cur_text:
            end_t = max(cur_start + 0.04, t_val)
            words.append((cur_text, cur_start, end_t, _word_prob()))
            cur_text = piece
            cur_start = t_val
            cur_probs = [tok_p]
        elif not cur_text:
            cur_text = piece
            cur_start = t_val
            cur_probs = [tok_p]
        else:
            cur_text += piece
            cur_probs.append(tok_p)
    if cur_text:
        end_t = max(cur_start + 0.05, min(audio_dur_s, cur_start + 0.35))
        words.append((cur_text, cur_start, end_t, _word_prob()))
    return words


def _build_eu_language_detector():
    """Build a fast Rust-backed Lingua detector scoped to Parakeet v3's European languages."""
    try:
        from lingua import Language, LanguageDetectorBuilder

        langs = [getattr(Language, name) for name in _PARAKEET_LINGUA_NAMES if hasattr(Language, name)]
        if not langs:
            return None
        return LanguageDetectorBuilder.from_languages(*langs).build()
    except Exception:
        return None


def _detect_text_language(
    detector,
    text: str,
    requested_lang: Optional[str],
    prev_lang: Optional[str],
    allowed_languages: Optional[List[str]] = None,
) -> Tuple[str, float]:
    if requested_lang:
        return requested_lang, 1.0

    allowed = normalize_allowed_languages(allowed_languages)
    if len(allowed) == 1:
        return allowed[0], 1.0

    allowed_set = set(allowed)
    safe_prev = prev_lang if (prev_lang and (not allowed_set or prev_lang in allowed_set)) else None
    fallback_lang = safe_prev or (allowed[0] if allowed else "en")

    cleaned = text.strip()
    if not cleaned:
        return fallback_lang, 0.0

    word_count = len(re.findall(r"\w+", cleaned))
    if detector is None:
        return safe_prev or (allowed[0] if allowed else "nl"), 0.5

    try:
        vals = detector.compute_language_confidence_values(cleaned)
        if not vals:
            return fallback_lang, 0.0

        if allowed_set:
            filtered = [
                (v.language.iso_code_639_1.name.lower(), float(v.value))
                for v in vals
                if v.language.iso_code_639_1.name.lower() in allowed_set
            ]
            if not filtered:
                return fallback_lang, 0.0
            filtered.sort(key=lambda x: x[1], reverse=True)
            top_code, top_conf = filtered[0]
            allowed_total = sum(p for _, p in filtered)
            rel_conf = (top_conf / allowed_total) if allowed_total > 1e-9 else 0.0

            # Very short 1-2 word interjections ("okay", "ja", "hm") are ambiguous across Germanic langs.
            if word_count <= 2 and rel_conf < 0.60 and safe_prev:
                return safe_prev, 0.60
            if top_conf < 0.05 and rel_conf < 0.65 and safe_prev:
                return safe_prev, 0.55
            return top_code, top_conf

        top = vals[0]
        top_code = top.language.iso_code_639_1.name.lower()
        top_conf = float(top.value)

        # Very short 1-2 word interjections ("okay", "ja", "hm") are ambiguous across Germanic langs.
        if word_count <= 2 and top_conf < 0.55 and safe_prev:
            return safe_prev, 0.60
        if top_conf < 0.35 and safe_prev:
            return safe_prev, 0.55
        return top_code, top_conf
    except Exception:
        return fallback_lang, 0.0


def _transcribe_whisper_single_pass(
    model,
    audio: np.ndarray,
    *,
    language: Optional[str],
    beam_size: int,
    best_of: int,
    patience: float,
    temperature: float | List[float] | Tuple[float, ...],
    condition_on_previous_text: bool,
    word_timestamps: bool,
    without_timestamps: bool,
    initial_prompt: Optional[str],
    hotwords: Optional[str],
    no_speech_threshold: float,
    compression_ratio_threshold: float,
    log_prob_threshold: Optional[float] = -1.0,
    hallucination_silence_threshold: Optional[float] = None,
    allowed_languages: Optional[List[str]] = None,
):
    """Run Whisper with single-pass encoder reuse when auto-detecting language.

    `faster-whisper` 1.2.x encodes the full 30s mel spectrogram TWICE whenever `language=None`
    (once inside `detect_language()`, then discards `encoder_output` and encodes again in
    `generate_segments()`), doubling latency (+390 ms on RTX 3050). For <=30s VAD chunks we
    encode ONCE, run `model.detect_language(encoder_output)` in ~1 ms, and pass that exact
    `encoder_output` straight into `generate_segments()`.
    """
    allowed = normalize_allowed_languages(allowed_languages)
    if language is None and len(allowed) == 1:
        language = allowed[0]

    if language is None and model.model.is_multilingual and audio.size <= 30 * 16000:
        try:
            from faster_whisper.tokenizer import Tokenizer
            from faster_whisper.transcribe import (
                TranscriptionInfo,
                TranscriptionOptions,
                get_suppressed_tokens,
                pad_or_trim,
            )

            features = model.feature_extractor(audio)
            nb_max = model.feature_extractor.nb_max_frames
            segment = pad_or_trim(features[:, :nb_max])
            encoder_output = model.encode(segment)

            results = model.model.detect_language(encoder_output)[0]
            all_probs = [(tok[2:-2], float(prob)) for (tok, prob) in results]
            if allowed:
                allowed_set = set(allowed)
                filtered = [(code, prob) for (code, prob) in all_probs if code in allowed_set]
                if filtered:
                    filtered.sort(key=lambda x: x[1], reverse=True)
                    det_lang, det_prob = filtered[0]
                    all_probs = filtered
                else:
                    det_lang, det_prob = allowed[0], 0.0
            else:
                det_lang, det_prob = all_probs[0]

            tokenizer = Tokenizer(
                model.hf_tokenizer,
                model.model.is_multilingual,
                task="transcribe",
                language=det_lang,
            )
            temps = list(temperature) if isinstance(temperature, (list, tuple)) else [float(temperature)]
            options = TranscriptionOptions(
                beam_size=beam_size,
                best_of=best_of,
                patience=patience,
                length_penalty=1.0,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                log_prob_threshold=log_prob_threshold,
                no_speech_threshold=no_speech_threshold,
                compression_ratio_threshold=compression_ratio_threshold,
                condition_on_previous_text=condition_on_previous_text,
                prompt_reset_on_temperature=0.5,
                temperatures=temps,
                initial_prompt=initial_prompt,
                prefix=None,
                suppress_blank=True,
                suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
                without_timestamps=without_timestamps,
                max_initial_timestamp=1.0,
                word_timestamps=word_timestamps,
                prepend_punctuations="\"'“¿([{-",
                append_punctuations="\"'.。,，!！?？:：”)]}、",
                multilingual=False,
                max_new_tokens=None,
                clip_timestamps="0",
                hallucination_silence_threshold=hallucination_silence_threshold,
                hotwords=hotwords,
            )
            segments_iter = model.generate_segments(features, tokenizer, options, False, encoder_output)
            dur = float(audio.size) / 16000.0
            info = TranscriptionInfo(
                language=det_lang,
                language_probability=det_prob,
                duration=dur,
                duration_after_vad=dur,
                all_language_probs=all_probs,
                transcription_options=options,
                vad_options=None,
            )
            return segments_iter, info
        except Exception as exc:
            logger.warning("Single-pass Whisper fast-path fallback: %s", exc)

    fallback_lang = language
    if fallback_lang is None and allowed:
        if len(allowed) == 1:
            fallback_lang = allowed[0]
        elif model.model.is_multilingual:
            try:
                det_res = model.detect_language(audio)
                raw_probs = det_res[2] if isinstance(det_res, tuple) and len(det_res) >= 3 else []
                allowed_set = set(allowed)
                best_code = None
                best_p = -1.0
                for tok, p in raw_probs:
                    code = (
                        tok[2:-2]
                        if isinstance(tok, str) and tok.startswith("<|") and tok.endswith("|>")
                        else str(tok)
                    )
                    if code in allowed_set and float(p) > best_p:
                        best_p = float(p)
                        best_code = code
                fallback_lang = best_code or allowed[0]
            except Exception as exc:
                logger.warning(
                    "Fallback allowed-language detect failed (%s); defaulting to %s",
                    exc,
                    allowed[0],
                )
                fallback_lang = allowed[0]
        else:
            fallback_lang = allowed[0]

    return model.transcribe(
        audio,
        language=fallback_lang,
        beam_size=beam_size,
        best_of=best_of,
        patience=patience,
        temperature=temperature,
        condition_on_previous_text=condition_on_previous_text,
        vad_filter=False,
        word_timestamps=word_timestamps,
        without_timestamps=without_timestamps,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
        no_speech_threshold=no_speech_threshold,
        compression_ratio_threshold=compression_ratio_threshold,
        log_prob_threshold=log_prob_threshold,
        hallucination_silence_threshold=hallucination_silence_threshold,
    )


def _whisper_worker_loop(conn, spec: dict) -> None:
    """Isolated child worker running faster-whisper (CTranslate2 CUDA/CPU)."""
    from faster_whisper import WhisperModel

    try:
        t0 = time.perf_counter()
        if not spec["cached"]:
            conn.send({"event": "downloading", "detail": f"Downloading {spec['label']}…"})
        else:
            conn.send({"event": "waking", "detail": f"Loading {spec['label']} on {spec['device'].upper()}…"})

        model = WhisperModel(
            spec["model_name"],
            device=spec["device"],
            compute_type=spec["compute_type"],
            download_root=spec["download_root"],
        )
        # Warm CUDA/CT2 kernels once on 0.5s silence.
        dummy = np.zeros(8000, dtype=np.float32)
        list(model.transcribe(dummy, beam_size=1, best_of=1, temperature=0.0, language="en")[0])
        conn.send({"ok": True, "load_s": round(time.perf_counter() - t0, 2)})
    except Exception as exc:
        conn.send({"ok": False, "error": str(exc)})
        return

    beam_size = int(spec["beam_size"])
    allow_wt = bool(spec.get("allow_word_timestamps", True))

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
            allowed_langs = normalize_allowed_languages(req.get("allowed_languages"))
            if lang is None and len(allowed_langs) == 1:
                lang = allowed_langs[0]
            initial_prompt, hotwords = _build_prompt(req.get("keywords") or [], req.get("prev_context"))

            if cmd == "interim":
                # Reuse cached high-confidence language hint on follow-up interims of the same utterance.
                if lang is None and req.get("lang_hint"):
                    hint = normalize_whisper_language(req.get("lang_hint"))
                    if hint and (not allowed_langs or hint in allowed_langs):
                        lang = hint
                segments_iter, info = _transcribe_whisper_single_pass(
                    model,
                    audio,
                    language=lang,
                    beam_size=1,
                    best_of=1,
                    patience=1.0,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    word_timestamps=False,
                    without_timestamps=True,
                    initial_prompt=initial_prompt,
                    hotwords=hotwords,
                    no_speech_threshold=0.65,
                    compression_ratio_threshold=2.2,
                    allowed_languages=allowed_langs,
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
                out_lang = info.language or (lang or (allowed_langs[0] if allowed_langs else "nl"))
                if lang is None and allowed_langs and out_lang not in allowed_langs:
                    out_lang = allowed_langs[0]
                conn.send(
                    {
                        "ok": True,
                        "text": full,
                        "language": out_lang,
                        "language_probability": float(info.language_probability or 0.0),
                        "words": [],
                        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    }
                )
            else:
                need_wt = bool(req.get("need_word_timestamps", False)) and allow_wt
                # Keep best_of=1 (no OOM spikes), with single fast 0.2 temperature fallback only
                # when temp=0.0 hits high compression_ratio (>2.5) or very low logprob (<-1.3).
                # Avoid hallucination_silence_threshold (drops real fast speech on DTW jitter).
                final_beam = 1 if (need_wt and beam_size > 2) else beam_size
                segments_iter, info = _transcribe_whisper_single_pass(
                    model,
                    audio,
                    language=lang,
                    beam_size=final_beam,
                    best_of=1,
                    patience=1.0,
                    temperature=(0.0, 0.2),
                    condition_on_previous_text=False,
                    word_timestamps=need_wt,
                    without_timestamps=not need_wt,
                    initial_prompt=initial_prompt,
                    hotwords=hotwords,
                    no_speech_threshold=0.75,
                    compression_ratio_threshold=2.5,
                    log_prob_threshold=-1.3,
                    hallucination_silence_threshold=None,
                    allowed_languages=allowed_langs,
                )
                texts = []
                words = []
                logprobs_acc = []
                for seg in segments_iter:
                    # Silero VAD v5 already verified speech; only discard high-confidence silence
                    # so fast/quiet/accented speech is never silently dropped.
                    if seg.no_speech_prob > 0.88:
                        continue
                    if seg.avg_logprob < -1.45 and seg.no_speech_prob > 0.65:
                        continue
                    t = seg.text.strip()
                    if not t or is_hallucination(t):
                        continue
                    texts.append(t)
                    logprobs_acc.append(float(seg.avg_logprob))
                    if need_wt and seg.words:
                        for w in seg.words:
                            words.append((w.word, float(w.start), float(w.end), round(float(w.probability), 3)))
                full = " ".join(texts).strip()
                if is_hallucination(full):
                    full = ""
                    words = []
                avg_lp = round(sum(logprobs_acc) / len(logprobs_acc), 4) if logprobs_acc else None
                conf_src = "whisper_dtw" if (need_wt and words) else "segment_only"
                out_lang = info.language or (lang or (allowed_langs[0] if allowed_langs else "nl"))
                if lang is None and allowed_langs and out_lang not in allowed_langs:
                    out_lang = allowed_langs[0]
                conn.send(
                    {
                        "ok": True,
                        "text": full,
                        "language": out_lang,
                        "language_probability": float(info.language_probability or 0.0),
                        "words": words,
                        "avg_logprob": avg_lp,
                        "confidence_source": conf_src,
                        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    }
                )
        except Exception as exc:
            conn.send({"ok": False, "error": str(exc)})


def _onnx_asr_worker_loop(conn, spec: dict) -> None:
    """Isolated child worker running NVIDIA Parakeet TDT 0.6B v3 INT8 via onnx-asr on AVX-512 CPU (0 MiB VRAM)."""
    import onnx_asr
    import onnxruntime as ort
    from huggingface_hub import snapshot_download

    try:
        t0 = time.perf_counter()
        local_dir = Path(spec["download_root"]) / spec["preset_id"]
        local_dir.mkdir(parents=True, exist_ok=True)

        enc_file = local_dir / "encoder-model.int8.onnx"
        if not enc_file.exists():
            conn.send({"event": "downloading", "detail": f"Downloading {spec['label']} INT8 (~640 MB)…"})
            snapshot_download(
                repo_id=spec["hf_repo"],
                local_dir=str(local_dir),
                allow_patterns=[
                    "*int8*",
                    "nemo128.onnx",
                    "vocab.txt",
                    "tokens.txt",
                    "config.json",
                ],
            )

        conn.send({"event": "waking", "detail": f"Loading {spec['label']} on AVX-512 CPU (0 MiB VRAM)…"})
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(spec.get("cpu_threads", 6))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3

        model = onnx_asr.load_model(
            spec["model_name"],
            path=str(local_dir),
            quantization="int8",
            providers=["CPUExecutionProvider"],
            sess_options=so,
        )
        model_ts = model.with_timestamps()
        detector = _build_eu_language_detector()

        # Warm ONNX CPU kernels + Lingua FST once (non-zero 1.5s signal warms encoder + decoder).
        t_axis = np.linspace(0.0, 1.5, 24000, dtype=np.float32)
        dummy = (0.04 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        _ = model.recognize(dummy, sample_rate=16000)
        if detector is not None:
            _ = detector.compute_language_confidence_values("Goedemorgen iedereen, hello world.")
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
            audio = np.asarray(req["audio"], dtype=np.float32)
            audio_dur_s = float(audio.size) / 16000.0
            req_lang = normalize_whisper_language(req.get("source_language"))
            prev_lang = normalize_whisper_language(req.get("lang_hint"))
            allowed_langs = normalize_allowed_languages(req.get("allowed_languages"))
            need_wt = bool(req.get("need_word_timestamps", False)) and cmd != "interim"

            words: List[Tuple[str, float, float, float]] = []
            avg_lp: Optional[float] = None
            conf_src = "segment_only"
            if need_wt:
                # Version-safe request for real TDT token logprobs in onnx-asr (>=0.7+).
                try:
                    res = model_ts.recognize(audio, sample_rate=16000, need_logprobs=True)
                except TypeError:
                    res = model_ts.recognize(audio, sample_rate=16000)
                if isinstance(res, str):
                    full = res.strip()
                else:
                    full = str(getattr(res, "text", "") or "").strip()
                    toks = list(getattr(res, "tokens", None) or [])
                    ts_list = list(getattr(res, "timestamps", None) or [])
                    raw_lp = getattr(res, "logprobs", None)
                    lp_list = [float(x) for x in raw_lp] if raw_lp is not None and len(raw_lp) == len(toks) else None
                    words = _tokens_to_words(toks, ts_list, audio_dur_s, logprobs=lp_list)
                    if lp_list:
                        avg_lp = round(sum(lp_list) / len(lp_list), 4)
                        conf_src = "tdt_logprob"
            else:
                res = model.recognize(audio, sample_rate=16000)
                full = res.strip() if isinstance(res, str) else str(getattr(res, "text", "") or "").strip()

            if is_hallucination(full):
                full = ""
                words = []
                avg_lp = None

            det_lang, det_prob = _detect_text_language(
                detector, full, req_lang, prev_lang, allowed_langs
            )
            conn.send(
                {
                    "ok": True,
                    "text": full,
                    "language": det_lang,
                    "language_probability": float(det_prob),
                    "words": words,
                    "avg_logprob": avg_lp,
                    "confidence_source": conf_src,
                    "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                }
            )
        except Exception as exc:
            conn.send({"ok": False, "error": str(exc)})


def _stt_worker_main(conn, spec: dict) -> None:
    if spec["backend"] == "onnx-cpu":
        _onnx_asr_worker_loop(conn, spec)
    else:
        _whisper_worker_loop(conn, spec)


StatusCallback = Callable[[str, SttPreset, str], None]


class SttEngine:
    """Thread-safe, final-priority, hot-switchable on-demand STT manager (0-VRAM sleeping)."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._preset: SttPreset = get_stt_preset(cfg.stt_preset)
        self._cond = threading.Condition(threading.Lock())
        self._busy: bool = False
        self._pending_finals: int = 0
        self._switching: bool = False
        self._loading: bool = False
        self._ctx = mp.get_context("spawn")
        self._proc: Optional[mp.Process] = None
        self._conn = None
        self._last_used: float = 0.0
        self._status_listeners: List[StatusCallback] = []
        self._listeners_lock = threading.Lock()
        logger.info(
            "SttEngine initialized in 0-VRAM sleeping mode (preset=%s, backend=%s, model=%s, compute=%s)",
            self._preset.id,
            self._preset.backend,
            self._preset.model_name,
            self._preset.compute_type,
        )

    @property
    def active_preset(self) -> SttPreset:
        return self._preset

    @property
    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def uses_gpu(self) -> bool:
        return self._preset.backend != "onnx-cpu" and self._preset.device == "cuda"

    @property
    def is_gpu_loaded(self) -> bool:
        return self.is_loaded and self.uses_gpu

    @property
    def last_used(self) -> float:
        return self._last_used

    def add_status_listener(self, cb: StatusCallback) -> None:
        with self._listeners_lock:
            if cb not in self._status_listeners:
                self._status_listeners.append(cb)

    def remove_status_listener(self, cb: StatusCallback) -> None:
        with self._listeners_lock:
            try:
                self._status_listeners.remove(cb)
            except ValueError:
                pass

    def _emit_status(self, state: str, preset: SttPreset, detail: str = "") -> None:
        with self._listeners_lock:
            cbs = list(self._status_listeners)
        for cb in cbs:
            try:
                cb(state, preset, detail)
            except Exception:
                pass

    def list_models_public(self) -> List[Dict]:
        out: List[Dict] = []
        for pid in STT_PRESET_ORDER:
            p = STT_PRESETS[pid]
            out.append(
                {
                    "id": p.id,
                    "label": p.label,
                    "tier": p.tier,
                    "backend": p.backend,
                    "model_name": p.model_name,
                    "vram_mib_est": p.vram_mib_est,
                    "latency_est": p.latency_est,
                    "languages": p.languages,
                    "description": p.description,
                    "supports_keywords": p.supports_keywords,
                    "cached": is_preset_cached(p, self.cfg.models_dir),
                    "recommended": p.recommended,
                }
            )
        return out

    def _build_worker_spec(self, preset: SttPreset) -> dict:
        cached = is_preset_cached(preset, self.cfg.models_dir)
        download_root = (
            str(self.cfg.onnx_asr_dir)
            if preset.backend == "onnx-cpu"
            else str(self.cfg.models_dir / "whisper")
        )
        return {
            "preset_id": preset.id,
            "label": preset.label,
            "backend": preset.backend,
            "model_name": preset.model_name,
            "hf_repo": preset.hf_repo,
            "device": preset.device,
            "compute_type": preset.compute_type,
            "beam_size": preset.beam_size,
            "allow_word_timestamps": preset.allow_word_timestamps,
            "download_root": download_root,
            "cached": cached,
            "cpu_threads": self.cfg.stt_cpu_threads,
        }

    def _ensure_loaded_exclusive(self) -> None:
        """Must be called while caller owns `self._busy = True`."""
        self._last_used = time.monotonic()
        if self.is_loaded and self._conn is not None:
            return
        self._shutdown_exclusive()
        preset = self._preset
        spec = self._build_worker_spec(preset)
        self._loading = True
        logger.info(
            "Waking STT worker (preset=%s, backend=%s, model=%s, compute=%s, cached=%s)...",
            preset.id,
            preset.backend,
            preset.model_name,
            preset.compute_type,
            spec["cached"],
        )
        self._emit_status(
            "downloading" if not spec["cached"] else "waking",
            preset,
            f"Downloading {preset.label}…" if not spec["cached"] else f"Loading {preset.label}…",
        )
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_stt_worker_main,
            args=(child_conn, spec),
            daemon=True,
        )
        proc.start()
        child_conn.close()

        deadline = time.monotonic() + (420.0 if not spec["cached"] else 120.0)
        ready = None
        try:
            while time.monotonic() < deadline:
                remaining = max(0.5, min(5.0, deadline - time.monotonic()))
                if not parent_conn.poll(remaining):
                    if not proc.is_alive():
                        raise RuntimeError(f"STT worker exited unexpectedly (exitcode={proc.exitcode})")
                    continue
                msg = parent_conn.recv()
                if "event" in msg:
                    self._emit_status(str(msg["event"]), preset, str(msg.get("detail") or ""))
                    continue
                ready = msg
                break
            if ready is None:
                raise RuntimeError(f"Timed out loading STT worker ({preset.label})")
            if not ready.get("ok"):
                raise RuntimeError(f"STT load failed ({preset.label}): {ready.get('error')}")
            self._proc = proc
            self._conn = parent_conn
            self._last_used = time.monotonic()
            load_s = ready.get("load_s", 0.0)
            logger.info("STT worker awake in %.2fs (preset=%s)", load_s, preset.id)
            self._emit_status("ready", preset, f"{preset.label} ready in {load_s:.1f}s")
        except Exception as exc:
            try:
                parent_conn.close()
            except Exception:
                pass
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)
            self._emit_status("error", preset, str(exc))
            raise
        finally:
            self._loading = False

    def _shutdown_exclusive(self) -> bool:
        """Must be called while caller owns `self._busy = True`."""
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
        with self._cond:
            while self._busy or self._switching:
                self._cond.wait()
            self._busy = True
        try:
            self._ensure_loaded_exclusive()
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def unload(self) -> bool:
        with self._cond:
            self._switching = True
            while self._busy:
                self._cond.wait()
            self._busy = True
        try:
            unloaded = self._shutdown_exclusive()
            if unloaded:
                logger.info(
                    "Unloaded STT worker (preset=%s -> 0 MiB VRAM / 0 MB model RAM)",
                    self._preset.id,
                )
            return unloaded
        finally:
            with self._cond:
                self._busy = False
                self._switching = False
                self._cond.notify_all()

    def set_preset(self, preset_or_model: str, wake_if_loaded: bool = True) -> Tuple[SttPreset, bool]:
        """Switch active STT preset safely.

        0-VRAM invariant: if worker is currently sleeping, updates preset in memory
        WITHOUT spawning any process or allocating GPU memory!
        If already awake, terminates old worker (100% VRAM/RAM release) and reloads.
        """
        pid = resolve_stt_preset_id(preset_or_model, default="")
        if not pid or pid not in STT_PRESETS:
            valid = ", ".join(STT_PRESET_ORDER)
            raise ValueError(f"Unknown STT preset '{preset_or_model}'. Valid presets: {valid}")
        target = STT_PRESETS[pid]

        with self._cond:
            self._switching = True
            while self._busy:
                self._cond.wait()
            self._busy = True

        try:
            if self._preset.id == target.id:
                return self._preset, False
            was_loaded = self.is_loaded
            if was_loaded:
                logger.info("Hot-switching active STT worker: %s -> %s", self._preset.id, target.id)
                self._shutdown_exclusive()
            else:
                logger.info("Updated sleeping STT preset: %s -> %s (0 MiB VRAM)", self._preset.id, target.id)
            self._preset = target
            if was_loaded and wake_if_loaded:
                self._ensure_loaded_exclusive()
                return self._preset, True
            return self._preset, False
        finally:
            with self._cond:
                self._busy = False
                self._switching = False
                self._cond.notify_all()

    def _exec_worker_exclusive(self, payload: dict) -> TranscriptionResult:
        self._ensure_loaded_exclusive()
        assert self._conn is not None
        try:
            self._conn.send(payload)
            if not self._conn.poll(60.0):
                raise RuntimeError("STT worker timed out")
            resp = self._conn.recv()
        except Exception:
            self._shutdown_exclusive()
            raise
        self._last_used = time.monotonic()
        if not resp.get("ok"):
            err = str(resp.get("error") or "")
            low = err.lower()
            if "cuda" in low or "out of memory" in low or "cudnn" in low or "cublas" in low:
                logger.warning("Resetting STT worker after CUDA error: %s", err)
                self._shutdown_exclusive()
            raise RuntimeError(f"STT error: {err}")
        words = [WordTiming(w[0], w[1], w[2], w[3]) for w in resp.get("words") or []]
        return TranscriptionResult(
            text=resp["text"],
            language=resp["language"],
            language_probability=resp["language_probability"],
            words=words,
            elapsed_ms=resp["elapsed_ms"],
            avg_logprob=resp.get("avg_logprob"),
            confidence_source=str(resp.get("confidence_source") or "segment_only"),
        )

    def transcribe_interim(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
        lang_hint: Optional[str] = None,
        should_abort: Optional[Callable[[], bool]] = None,
        allowed_languages: Optional[List[str]] = None,
    ) -> Optional[TranscriptionResult]:
        """Run a low-priority interim transcription; yields to finals and aborts if stale."""
        with self._cond:
            while self._busy or self._pending_finals > 0 or self._switching:
                if should_abort and should_abort():
                    return None
                self._cond.wait(timeout=0.06)
            if should_abort and should_abort():
                return None
            self._busy = True

        try:
            return self._exec_worker_exclusive(
                {
                    "cmd": "interim",
                    "audio": np.asarray(audio, dtype=np.float32),
                    "source_language": source_language,
                    "keywords": keywords,
                    "prev_context": prev_context,
                    "lang_hint": lang_hint,
                    "allowed_languages": normalize_allowed_languages(allowed_languages),
                }
            )
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def transcribe_final(
        self,
        audio: np.ndarray,
        source_language: Optional[str],
        keywords: List[str],
        prev_context: Optional[str] = None,
        need_word_timestamps: bool = False,
        lang_hint: Optional[str] = None,
        allowed_languages: Optional[List[str]] = None,
    ) -> TranscriptionResult:
        """Run a high-priority final transcription (preempts waiting interims)."""
        with self._cond:
            self._pending_finals += 1
            try:
                while self._busy or self._switching:
                    self._cond.wait()
                self._busy = True
            finally:
                self._pending_finals -= 1

        try:
            return self._exec_worker_exclusive(
                {
                    "cmd": "final",
                    "audio": np.asarray(audio, dtype=np.float32),
                    "source_language": source_language,
                    "keywords": keywords,
                    "prev_context": prev_context,
                    "need_word_timestamps": need_word_timestamps,
                    "lang_hint": lang_hint,
                    "allowed_languages": normalize_allowed_languages(allowed_languages),
                }
            )
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()


# Backwards-compatible alias
WhisperEngine = SttEngine
