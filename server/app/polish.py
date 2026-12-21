"""Preemptible post-call studio polish coordinator (0 MiB idle VRAM, Zero-Gate default).

Runs sequentially so ONLY ONE heavy GPU model is resident at a time:
  1. Decode uploaded dual-track audio (`.m4a`/`.opus`/`.wav`) via ffmpeg to 16 kHz float32 PCM.
  2. Optionally re-transcribe (`re_transcribe=True`) with LLM stopped -> STT gets full 4 GB GPU!
     Splits stereo channels (`ch0=mic`, `ch1=sys`) so "You" is cleanly isolated from remote voices.
  3. Run global offline diarization (`pyannote/speaker-diarization-community-1` ONLY if `HF_TOKEN`
     is configured and `pyannote.audio` is installed; otherwise Zero-Gate pure-numpy
     **spectral-wespeaker-vbx**: k-NN cosine affinity -> eigengap speaker count -> spectral
     k-means++ -> log-domain Viterbi temporal smoothing -> EventKit soft-prior profile matching!).
  4. Unload STT back to 0 MiB VRAM, wake llama-server with FULL GPU (`ngl=36`), generate 3-7
     grounded chapter `beats[]` using `[S##]` aliases, then restore normal idle sleep behavior.

Instant preemption: any live WebSocket session or `DELETE /v1/meetings/{id}/polish` cancels
the active polish job at the next chunk boundary (<1.5s) and frees GPU memory cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ServerConfig, filter_glossary_terms
from .gpu_manager import ManagedLlamaServer
from .llm_router import LlmPriorityRouter
from .speakers import (
    SPEAKER_PALETTE,
    SELF_COLOR,
    SpeakerEmbedder,
    SpeakerStore,
    global_spectral_vbx_cluster,
    l2_normalize,
)
from .stt import SttEngine
from .vad import SAMPLE_RATE, WINDOW_SAMPLES, SileroVadModel

logger = logging.getLogger("dutchie.polish")


class PolishCancelledError(RuntimeError):
    """Raised when a polish job is cancelled by user or preempted by a live meeting."""


@dataclass
class _ActiveJob:
    meeting_id: str
    cancel: threading.Event = field(default_factory=threading.Event)
    reason: str = "cancelled"


def decode_audio_ffmpeg(audio_path: Path, target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Decode any ffmpeg-supported container (`.m4a`, `.opus`, `.wav`, `.ogg`) to float32 PCM.

    Returns `(samples, channels)` where `samples` is shape `(N,)` for mono or `(N, 2)` for stereo.
    """
    # Probe channel count first via ffprobe (fallback to 1 if unavailable).
    channels = 1
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=channels",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=10.0,
            text=True,
        ).strip()
        if out:
            c = int(out.splitlines()[0].strip())
            channels = 2 if c >= 2 else 1
    except Exception:
        channels = 1

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(audio_path),
        "-ac", str(channels),
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300.0)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "ignore").strip()[:300]
        raise RuntimeError(f"ffmpeg decode failed: {err or f'exit {proc.returncode}'}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if raw.size == 0:
        return np.zeros((0,), dtype=np.float32), channels
    if channels == 2:
        n_frames = raw.size // 2
        return raw[: n_frames * 2].reshape(n_frames, 2), 2
    return raw, 1


def _segment_channel_vad(
    audio: np.ndarray,
    vad_model: SileroVadModel,
    *,
    min_silence_ms: int = 550,
    min_speech_ms: int = 220,
    max_chunk_s: float = 18.0,
    threshold: float = 0.45,
) -> List[Tuple[int, int]]:
    """Return `(start_sample, end_sample)` speech spans for offline batch re-transcription."""
    if audio.size < WINDOW_SAMPLES:
        return []
    frame_ms = (WINDOW_SAMPLES / SAMPLE_RATE) * 1000.0
    min_sil_frames = max(6, int(min_silence_ms / frame_ms))
    min_sp_frames = max(4, int(min_speech_ms / frame_ms))
    max_frames = int(max_chunk_s * 1000.0 / frame_ms)
    pre_roll = 8

    stream = vad_model.create_stream()
    n_frames = audio.size // WINDOW_SAMPLES
    spans: List[Tuple[int, int]] = []
    in_sp = False
    sp_start = 0
    sp_frames = 0
    sil_frames = 0

    for i in range(n_frames):
        frame = audio[i * WINDOW_SAMPLES : (i + 1) * WINDOW_SAMPLES]
        prob = stream.process_frame(frame)
        if not in_sp:
            if prob >= threshold:
                in_sp = True
                sp_start = max(0, i - pre_roll)
                sp_frames = 1
                sil_frames = 0
        else:
            if prob >= threshold * 0.72:
                sp_frames += 1
                sil_frames = 0
            else:
                sil_frames += 1
            dur_frames = i - sp_start + 1
            if sil_frames >= min_sil_frames or dur_frames >= max_frames:
                end_frame = max(sp_start + 1, i - max(0, sil_frames - 4))
                if sp_frames >= min_sp_frames:
                    spans.append((sp_start * WINDOW_SAMPLES, min(audio.size, end_frame * WINDOW_SAMPLES)))
                in_sp = False
                sp_frames = 0
                sil_frames = 0

    if in_sp and sp_frames >= min_sp_frames:
        spans.append((sp_start * WINDOW_SAMPLES, audio.size))
    return spans


def _try_pyannote_diarize(audio_mono: np.ndarray, hf_token: str) -> Optional[List[Tuple[float, float, str]]]:
    """Optional gated upgrade: runs pyannote/speaker-diarization-community-1 ONLY if installed + HF_TOKEN."""
    if not hf_token:
        return None
    try:
        import torch
        from pyannote.audio import Pipeline  # type: ignore

        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=hf_token)
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
        waveform = torch.from_numpy(audio_mono.astype(np.float32)).unsqueeze(0)
        diar = pipe({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        ann = getattr(diar, "exclusive_speaker_diarization", None) or getattr(diar, "speaker_diarization", diar)
        turns: List[Tuple[float, float, str]] = []
        for turn, _, label in ann.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(label)))
        return turns
    except Exception as exc:
        logger.info("Optional pyannote upgrade unavailable (%s); using zero-gate spectral-wespeaker-vbx", exc)
        return None


def _assign_pyannote_label(start_s: float, end_s: float, turns: Sequence[Tuple[float, float, str]]) -> Optional[str]:
    best_lbl: Optional[str] = None
    best_ov = 0.0
    for ts, te, lbl in turns:
        ov = min(end_s, te) - max(start_s, ts)
        if ov > best_ov:
            best_ov = ov
            best_lbl = lbl
    return best_lbl


def _match_existing_segment_id(
    seg: dict,
    existing_segments: Sequence[dict],
) -> Optional[str]:
    """Return ID of best-overlapping existing segment (same channel, overlap >= 0.25) so Rust
    can preserve `user_edited` and `manual_speaker_lock` non-destructively."""
    if seg.get("id"):
        return str(seg["id"])
    if not existing_segments:
        return None
    s0 = int(seg.get("start_ms") or 0)
    e0 = int(seg.get("end_ms") or s0 + 500)
    dur0 = max(1, e0 - s0)
    ch0 = str(seg.get("channel") or "sys")
    best_id: Optional[str] = None
    best_ratio = 0.0
    for ex in existing_segments:
        ex_id = ex.get("id")
        if not ex_id:
            continue
        ex_ch = str(ex.get("channel") or ("mic" if ex.get("is_self") else "sys"))
        if ex_ch != ch0:
            continue
        s1 = int(ex.get("start_ms") or ex.get("offset_ms") or 0)
        e1 = int(ex.get("end_ms") or (s1 + max(int(ex.get("duration_ms") or 1000), 500)))
        ov = min(e0, e1) - max(s0, s1)
        if ov <= 0:
            continue
        union = max(1, max(e0, e1) - min(s0, s1))
        ratio = max(ov / dur0, ov / union)
        if ratio > best_ratio:
            best_ratio = ratio
            best_id = str(ex_id)
    return best_id if best_ratio >= 0.25 else None


class PolishCoordinator:
    """Single-flight preemptible post-call polish engine."""

    def __init__(
        self,
        cfg: ServerConfig,
        vad: SileroVadModel,
        stt: SttEngine,
        embedder: SpeakerEmbedder,
        speakers: SpeakerStore,
        llama: ManagedLlamaServer,
        router: LlmPriorityRouter,
    ):
        self.cfg = cfg
        self.vad = vad
        self.stt = stt
        self.embedder = embedder
        self.speakers = speakers
        self.llama = llama
        self.router = router
        self._lock = threading.Lock()
        self._active: Optional[_ActiveJob] = None

    @property
    def active_meeting_id(self) -> Optional[str]:
        with self._lock:
            return self._active.meeting_id if self._active else None

    def cancel(self, meeting_id: str, reason: str = "cancelled") -> bool:
        with self._lock:
            if self._active is not None and self._active.meeting_id == meeting_id:
                self._active.reason = reason
                self._active.cancel.set()
                return True
            return False

    def preempt_all(self, reason: str = "live_session_started") -> bool:
        with self._lock:
            if self._active is not None:
                logger.info("Preempting in-flight polish (%s): %s", self._active.meeting_id, reason)
                self._active.reason = reason
                self._active.cancel.set()
                return True
            return False

    def _check_cancel(self, job: _ActiveJob) -> None:
        if job.cancel.is_set():
            raise PolishCancelledError(f"Polish {job.meeting_id} {job.reason}")

    async def run_polish(
        self,
        *,
        meeting_id: str,
        audio_path: Optional[Path],
        metadata: dict,
        has_live_sessions: bool,
    ) -> dict:
        if has_live_sessions:
            raise RuntimeError("live_session_active")

        job = _ActiveJob(meeting_id=meeting_id)
        with self._lock:
            if self._active is not None:
                raise RuntimeError("polish_already_running")
            self._active = job

        orig_preset_id = self.stt.active_preset.id
        re_transcribe = bool(metadata.get("re_transcribe", False))
        attendee_names = [str(n).strip() for n in (metadata.get("attendee_names") or []) if str(n).strip()]
        glossary_terms = filter_glossary_terms(metadata.get("glossary_terms") or [], max_terms=25)
        allowed_langs = [str(x).strip().lower() for x in (metadata.get("allowed_languages") or []) if str(x).strip()]
        target_language = str(metadata.get("target_language") or "English").strip() or "English"
        existing_segments = list(metadata.get("existing_segments") or [])

        try:
            duration_ms = 0
            audio_pcm: Optional[np.ndarray] = None
            channels = 1

            if audio_path is not None and audio_path.exists() and audio_path.stat().st_size > 0:
                self._check_cancel(job)
                audio_pcm, channels = await asyncio.to_thread(decode_audio_ffmpeg, audio_path, SAMPLE_RATE)
                n_frames = audio_pcm.shape[0] if audio_pcm.ndim >= 1 else 0
                duration_ms = int((n_frames / SAMPLE_RATE) * 1000)

            self._check_cancel(job)

            # Build working segments either from re-transcription or from existing draft segments.
            segments: List[dict] = []
            engine_used = "existing-draft"
            if re_transcribe and audio_pcm is not None and audio_pcm.shape[0] >= SAMPLE_RATE:
                # Release LLM VRAM first so STT gets full 4 GB GPU!
                await self.llama.stop()
                self._check_cancel(job)
                # Prefer Whisper Large-v3 when cached, else stay on current preset.
                from .config import STT_PRESETS, is_preset_cached

                target_pid = (
                    "whisper-large-v3"
                    if is_preset_cached(STT_PRESETS["whisper-large-v3"], self.cfg.models_dir)
                    else orig_preset_id
                )
                if target_pid != orig_preset_id:
                    await asyncio.to_thread(self.stt.set_preset, target_pid, False)
                await asyncio.to_thread(self.stt.ensure_loaded)
                engine_used = self.stt.active_preset.model_name

                ch_list: List[Tuple[str, np.ndarray]] = (
                    [("mic", audio_pcm[:, 0]), ("sys", audio_pcm[:, 1])]
                    if channels == 2
                    else [("sys", audio_pcm)]
                )
                for ch_name, ch_audio in ch_list:
                    self._check_cancel(job)
                    spans = await asyncio.to_thread(_segment_channel_vad, ch_audio, self.vad)
                    prev_text = ""
                    prev_lang: Optional[str] = None
                    for s_idx, e_idx in spans:
                        self._check_cancel(job)
                        clip = ch_audio[s_idx:e_idx]
                        res = await asyncio.to_thread(
                            self.stt.transcribe_final,
                            clip,
                            "auto",
                            glossary_terms[:20] if self.stt.active_preset.supports_keywords else [],
                            prev_text,
                            False,
                            prev_lang,
                            allowed_langs,
                        )
                        if not res.text:
                            continue
                        prev_text = res.text
                        prev_lang = res.language or prev_lang
                        segments.append(
                            {
                                "id": None,
                                "start_ms": int((s_idx / SAMPLE_RATE) * 1000),
                                "end_ms": int((e_idx / SAMPLE_RATE) * 1000),
                                "channel": ch_name,
                                "text": res.text,
                                "english": None,
                                "language": res.language or "",
                                "is_self": (ch_name == "mic" and channels == 2),
                            }
                        )
                segments.sort(key=lambda s: (s["start_ms"], 0 if s["channel"] == "mic" else 1))
                # Always unload STT back to 0 MiB VRAM before LLM beats stage!
                await asyncio.to_thread(self.stt.unload)
                if target_pid != orig_preset_id:
                    await asyncio.to_thread(self.stt.set_preset, orig_preset_id, False)
            else:
                for idx, ex in enumerate(existing_segments, start=1):
                    start_ms = int(ex.get("start_ms") or ex.get("offset_ms") or 0)
                    dur_ms = int(ex.get("duration_ms") or 0)
                    end_ms = int(ex.get("end_ms") or (start_ms + max(dur_ms, 1000)))
                    ch_name = str(ex.get("channel") or ("mic" if ex.get("is_self") else "sys"))
                    segments.append(
                        {
                            "id": ex.get("id"),
                            "alias": str(ex.get("alias") or f"S{idx}").strip().upper(),
                            "start_ms": max(0, start_ms),
                            "end_ms": max(start_ms + 200, end_ms),
                            "channel": ch_name,
                            "text": str(ex.get("text") or "").strip(),
                            "english": ex.get("english"),
                            "language": str(ex.get("language") or ""),
                            "is_self": bool(ex.get("is_self", False)),
                        }
                    )
                if not duration_ms and segments:
                    duration_ms = max(s["end_ms"] for s in segments)

            self._check_cancel(job)

            # Ensure compact S## aliases exist for cluster/beat reporting.
            for idx, seg in enumerate(segments, start=1):
                if not seg.get("alias"):
                    seg["alias"] = f"S{idx}"

            # Stage 2: Global offline diarization (optional pyannote upgrade if HF_TOKEN set, else Zero-Gate spectral-wespeaker-vbx).
            diarize_engine = "spectral-wespeaker-vbx"
            sys_indices = [i for i, s in enumerate(segments) if not (s["channel"] == "mic" and channels == 2 and s.get("is_self"))]
            hf_token = os.environ.get("HF_TOKEN", "").strip()
            pyannote_turns = None
            if hf_token and audio_pcm is not None and sys_indices:
                mono_for_diar = audio_pcm[:, 1] if channels == 2 else audio_pcm
                pyannote_turns = await asyncio.to_thread(_try_pyannote_diarize, mono_for_diar, hf_token)
                if pyannote_turns:
                    diarize_engine = "pyannote-community-1+wespeaker"

            self._check_cancel(job)

            # Extract per-segment WeSpeaker embeddings (0 MiB VRAM CPU) when audio is available.
            seg_embs: List[Optional[np.ndarray]] = [None] * len(segments)
            seg_voiced: List[float] = [0.0] * len(segments)
            if audio_pcm is not None:
                for i in sys_indices:
                    self._check_cancel(job)
                    seg = segments[i]
                    ch_arr = (
                        audio_pcm[:, 0]
                        if (channels == 2 and seg["channel"] == "mic")
                        else (audio_pcm[:, 1] if channels == 2 else audio_pcm)
                    )
                    s_idx = max(0, int((seg["start_ms"] / 1000.0) * SAMPLE_RATE))
                    e_idx = min(ch_arr.shape[0], int((seg["end_ms"] / 1000.0) * SAMPLE_RATE))
                    if e_idx - s_idx >= 8000:
                        emb, vs = await asyncio.to_thread(
                            self.embedder.extract, ch_arr[s_idx:e_idx], True, 0.70
                        )
                        seg_embs[i] = emb
                        seg_voiced[i] = vs

            # Assign self profile for dual-track mic channel directly!
            self_prof = self.speakers.get_self_profile()
            for seg in segments:
                if seg["channel"] == "mic" and channels == 2 and seg.get("is_self"):
                    seg["speaker"] = self_prof.name if self_prof else "You"
                    seg["speaker_profile_id"] = self_prof.id if self_prof else None
                    seg["speaker_cluster_id"] = "mic_self"
                    seg["speaker_color"] = self_prof.color if self_prof else SELF_COLOR
                    seg["speaker_confidence"] = 0.96
                    seg["is_self"] = True

            # Global spectral + Viterbi clustering over all non-self segments with embeddings.
            items_for_cluster: List[Tuple[int, np.ndarray, float, int]] = []
            for i in sys_indices:
                emb = seg_embs[i]
                if emb is not None:
                    items_for_cluster.append((i, emb, seg_voiced[i], segments[i]["start_ms"]))

            clusters_out: List[dict] = []
            if items_for_cluster:
                assignments = await asyncio.to_thread(
                    global_spectral_vbx_cluster,
                    items_for_cluster,
                    self.speakers,
                    self.cfg,
                    attendee_names,
                )
                cluster_stats: Dict[str, dict] = {}
                for seg_i, info in assignments.items():
                    seg = segments[seg_i]
                    # If pyannote produced a clear turn label, retain it in cluster metadata.
                    if pyannote_turns:
                        py_lbl = _assign_pyannote_label(seg["start_ms"] / 1000.0, seg["end_ms"] / 1000.0, pyannote_turns)
                        if py_lbl and info["speaker_profile_id"] is None:
                            info["speaker_cluster_id"] = f"py_{py_lbl}"
                    seg["speaker"] = info["speaker"]
                    seg["speaker_profile_id"] = info["speaker_profile_id"]
                    seg["speaker_cluster_id"] = info["speaker_cluster_id"]
                    seg["speaker_color"] = info["speaker_color"]
                    seg["speaker_confidence"] = info["speaker_confidence"]
                    seg["is_self"] = bool(info["is_self"])
                    cid = info["speaker_cluster_id"]
                    st = cluster_stats.setdefault(
                        cid,
                        {
                            "cluster_id": cid,
                            "suggested_name": info["speaker"] if info["speaker_profile_id"] else None,
                            "segment_count": 0,
                            "total_ms": 0,
                            "sample_aliases": [],
                            "conf_sum": 0.0,
                        },
                    )
                    st["segment_count"] += 1
                    st["total_ms"] += max(0, seg["end_ms"] - seg["start_ms"])
                    st["conf_sum"] += float(info["speaker_confidence"])
                    if len(st["sample_aliases"]) < 3:
                        st["sample_aliases"].append(seg["alias"])

                # Fill short unembedded segments by nearest chronological neighbor on same channel.
                last_by_ch: Dict[str, dict] = {}
                for seg in segments:
                    ch = seg["channel"]
                    if seg.get("speaker_cluster_id"):
                        last_by_ch[ch] = seg
                    elif ch in last_by_ch:
                        prev = last_by_ch[ch]
                        seg["speaker"] = prev.get("speaker")
                        seg["speaker_profile_id"] = prev.get("speaker_profile_id")
                        seg["speaker_cluster_id"] = prev.get("speaker_cluster_id")
                        seg["speaker_color"] = prev.get("speaker_color")
                        seg["speaker_confidence"] = round(max(0.35, float(prev.get("speaker_confidence") or 0.5) * 0.8), 3)
                        seg["is_self"] = bool(prev.get("is_self", False))
                    else:
                        seg["speaker"] = "Speaker 1"
                        seg["speaker_profile_id"] = None
                        seg["speaker_cluster_id"] = "cluster_1"
                        seg["speaker_color"] = SPEAKER_PALETTE[0]
                        seg["speaker_confidence"] = 0.35

                for cid, st in cluster_stats.items():
                    clusters_out.append(
                        {
                            "cluster_id": cid,
                            "suggested_name": st["suggested_name"],
                            "segment_count": st["segment_count"],
                            "total_ms": st["total_ms"],
                            "sample_aliases": st["sample_aliases"],
                            "speaker_confidence": round(st["conf_sum"] / max(1, st["segment_count"]), 3),
                        }
                    )
                clusters_out.sort(key=lambda c: c["total_ms"], reverse=True)
            else:
                diarize_engine = "none"

            self._check_cancel(job)

            # Stage 3: Full-GPU chapter beats generation (STT is already unloaded -> ngl=36!).
            beats: List[dict] = []
            if segments:
                try:
                    await self.llama.ensure_running(override_ngl=36)
                    self._check_cancel(job)
                    beats = await self.router.generate_beats(
                        segments=segments,
                        target_language=target_language,
                        glossary_terms=glossary_terms,
                    )
                except PolishCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Post-call beats generation skipped: %s", exc)

            # Strip internal `alias` from segment output and attach `matched_existing_id` for edit preservation.
            clean_segments = [
                {
                    "id": s.get("id"),
                    "matched_existing_id": _match_existing_segment_id(s, existing_segments),
                    "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"],
                    "channel": s["channel"],
                    "text": s["text"],
                    "english": s.get("english"),
                    "language": s.get("language") or None,
                    "speaker": s.get("speaker"),
                    "speaker_profile_id": s.get("speaker_profile_id"),
                    "speaker_cluster_id": s.get("speaker_cluster_id"),
                    "speaker_color": s.get("speaker_color"),
                    "speaker_confidence": s.get("speaker_confidence"),
                    "is_self": bool(s.get("is_self", False)),
                }
                for s in segments
            ]

            return {
                "ok": True,
                "meeting_id": meeting_id,
                "engine": engine_used,
                "diarize_engine": diarize_engine,
                "segments": clean_segments,
                "clusters": clusters_out,
                "beats": beats,
                "duration_ms": duration_ms,
            }
        finally:
            with self._lock:
                if self._active is job:
                    self._active = None
