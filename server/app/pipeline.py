"""Real-time dual-channel streaming pipeline:
Echo suppression -> Silero VAD -> Sentence-boundary Whisper GPU -> WeSpeaker -> Local LLM -> Echo dedup.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import ServerConfig, filter_glossary_terms, normalize_allowed_languages
from .echo import EchoBleedSuppressor
from .repair import LiveTranscriptRepairer, should_promote_to_glossary
from .smart_turn import SmartTurnV3
from .speakers import SpeakerEmbedder, SpeakerProfile, SpeakerStore, SessionSpeakerTracker
from .stt import SttEngine, WordTiming
from .translator import LocalTranslator, needs_mixed_language_translation
from .vad import SAMPLE_RATE, WINDOW_SAMPLES, SileroVadModel, VadStream

logger = logging.getLogger("dutchie.pipeline")

PRE_ROLL_FRAMES = 9  # 9 * 32ms = 288ms pre-roll so word onsets are never clipped
WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class SessionConfig:
    session_id: str
    channels: int = 2
    sample_rate: int = SAMPLE_RATE
    audio_mode: str = "call"  # "call" | "room"
    source_language: str = "auto"
    target_language: str = "English"
    translate: bool = True
    keywords: List[str] = field(default_factory=list)
    allowed_languages: List[str] = field(default_factory=list)
    attendee_names: List[str] = field(default_factory=list)
    glossary_terms: List[str] = field(default_factory=list)
    context_terms: List[str] = field(default_factory=list)
    auto_repair: bool = True
    repair_denylist: List[dict] = field(default_factory=list)
    stt_model: Optional[str] = None


@dataclass
class FinalizedChunk:
    segment_id: str
    started_at: datetime
    audio: np.ndarray
    forced_cut: bool = False  # True when split by max_utterance_s while speaker kept talking


def normalize_words(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def text_overlap_ratio(a_words: List[str], b_words: List[str]) -> float:
    """Fraction of the shorter utterance's words (plus bigrams) found inside the other."""
    if not a_words or not b_words:
        return 0.0
    short, long_ = (a_words, b_words) if len(a_words) <= len(b_words) else (b_words, a_words)
    long_set = set(long_)
    unigram_hits = sum(1 for w in short if w in long_set)
    uni_ratio = unigram_hits / len(short)

    if len(short) >= 4 and len(long_) >= 4:
        short_bi = set(zip(short, short[1:]))
        long_bi = set(zip(long_, long_[1:]))
        bi_ratio = len(short_bi & long_bi) / max(1, len(short_bi))
        return max(uni_ratio, bi_ratio * 1.15)
    return uni_ratio


def longest_common_word_prefix(prev_text: str, curr_text: str) -> str:
    """LocalAgreement-2 helper: confirm words stable across consecutive interims."""
    a = prev_text.split()
    b = curr_text.split()
    out: List[str] = []
    for wa, wb in zip(a, b):
        if wa.strip(".,!?;:\"'").lower() == wb.strip(".,!?;:\"'").lower():
            out.append(wb)
        else:
            break
    return " ".join(out)


def find_sentence_split(
    words: List[WordTiming],
    total_dur_s: float,
    allow_word_fallback: bool = True,
) -> Optional[int]:
    """Find the best word index (exclusive) to end a forced-split utterance cleanly on a sentence/clause/word boundary.

    Returns split index `k` such that `words[:k]` is emitted now and `words[k:]` is carried
    forward as the start of the next utterance. When `allow_word_fallback` is True (forced cuts),
    falls back to the last clean word ending >= 0.50s before the hard cut so rapid uninterrupted
    speech is NEVER sliced mid-word or loses clipped syllables at the boundary.
    """
    if len(words) < 5 or total_dur_s < 3.0:
        return None

    # 1. Prefer strong sentence punctuation (. ? ! ;) leaving >= 1.6s emitted and 0.55..3.5s tail.
    for i in range(len(words) - 2, 1, -1):
        w = words[i].word.strip()
        if not w:
            continue
        tail_s = total_dur_s - words[i].end
        if w[-1] in ".?!;" and words[i].end >= 1.6 and 0.55 <= tail_s <= 3.5:
            return i + 1

    # 2. Next prefer a comma or natural inter-word pause (>= 120 ms) in the second half.
    for i in range(len(words) - 2, max(2, len(words) // 2 - 1), -1):
        w = words[i].word.strip()
        gap = words[i + 1].start - words[i].end
        tail_s = total_dur_s - words[i].end
        if ((w and w[-1] in ",:") or gap >= 0.12) and words[i].end >= 2.0 and 0.55 <= tail_s <= 3.5:
            return i + 1

    # 3. Forced-cut safety fallback: step back ~0.55-1.5s to a clean complete word boundary
    #    so the raw hard-cut edge (where a word is mid-phoneme) is re-transcribed cleanly
    #    with full context in the next chunk instead of clipping/hallucinating the cut word!
    if allow_word_fallback:
        for i in range(len(words) - 2, max(2, len(words) // 2), -1):
            tail_s = total_dur_s - words[i].end
            if words[i].end >= 2.5 and 0.50 <= tail_s <= 2.2:
                return i + 1

    return None


def strip_leading_overlap(prev_text: str, curr_text: str, max_overlap_words: int = 5) -> str:
    """If carried audio overlap caused 1..5 boundary words to repeat at the start of `curr_text`,
    trim those exact duplicated leading words cleanly while preserving punctuation."""
    if not prev_text or not curr_text:
        return curr_text
    prev_raw = prev_text.split()
    curr_raw = curr_text.split()
    if len(prev_raw) < 2 or len(curr_raw) < 2:
        return curr_text

    def _norm(w: str) -> str:
        return re.sub(r"[^\w]+", "", w.lower())

    prev_norm = [_norm(w) for w in prev_raw[-max_overlap_words:]]
    curr_norm = [_norm(w) for w in curr_raw[:max_overlap_words]]
    best_k = 0
    limit = min(len(prev_norm), len(curr_norm))
    for k in range(limit, 0, -1):
        if prev_norm[-k:] == curr_norm[:k] and any(prev_norm[-k:]):
            # Require >= 2 matching words OR a single long content word (>= 5 chars) to avoid
            # accidentally trimming legitimate short repeated words like "en" / "ja".
            if k >= 2 or len(prev_norm[-1]) >= 5:
                best_k = k
                break
    if best_k > 0 and best_k < len(curr_raw):
        return " ".join(curr_raw[best_k:]).strip()
    return curr_text


class ChannelTracker:
    """Streaming VAD + snappy sentence-boundary utterance state for one audio channel."""

    def __init__(
        self,
        name: str,
        vad_model: SileroVadModel,
        cfg: ServerConfig,
        smart_turn: Optional[SmartTurnV3] = None,
    ):
        self.name = name
        self.cfg = cfg
        self.vad: VadStream = vad_model.create_stream()
        self.smart_turn = smart_turn
        self.frame_carry = np.zeros(0, dtype=np.float32)
        self.pre_roll: Deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        self.in_speech = False
        self.speech_onset_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.last_turn_check_silence = 0
        self.smart_turn_incomplete = False
        self.utterance_frames: List[np.ndarray] = []
        self.segment_id: Optional[str] = None
        self.started_at: Optional[datetime] = None
        self.last_interim_at: float = 0.0
        self.last_interim_frames: int = 0
        self.last_interim_text: str = ""
        self.interim_in_flight: bool = False
        self.interim_lang_hint: Optional[str] = None
        self.prev_final_text: str = ""
        self.prev_final_lang: Optional[str] = None
        # Leftover audio carried over when a continuous monologue is split at a sentence boundary.
        self.carry_prefix: Optional[Tuple[datetime, np.ndarray]] = None

    def reset_utterance(self) -> None:
        self.in_speech = False
        self.speech_onset_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.last_turn_check_silence = 0
        self.smart_turn_incomplete = False
        self.utterance_frames.clear()
        self.segment_id = None
        self.started_at = None
        self.last_interim_at = 0.0
        self.last_interim_frames = 0
        self.last_interim_text = ""
        self.interim_lang_hint = None

    def set_carry_prefix(self, started_at: datetime, tail_audio: np.ndarray) -> None:
        if tail_audio.size >= 1600:  # >= 100ms
            max_carry = int(3.5 * SAMPLE_RATE)
            if tail_audio.size > max_carry:
                dropped_s = (tail_audio.size - max_carry) / SAMPLE_RATE
                started_at = started_at + timedelta(seconds=dropped_s)
                tail_audio = tail_audio[-max_carry:]
            self.carry_prefix = (started_at, tail_audio.copy())

    def consume_carry_prefix(self) -> Optional[Tuple[datetime, np.ndarray]]:
        c = self.carry_prefix
        self.carry_prefix = None
        return c

    def ingest(
        self,
        samples: np.ndarray,
        interim_interval_ms: Optional[int] = None,
    ) -> tuple[List[FinalizedChunk], Optional[tuple[str, np.ndarray]]]:
        """Feed float32 samples; returns (finalized_chunks, optional_interim_snapshot)."""
        if samples.size == 0:
            return [], None

        buf = np.concatenate([self.frame_carry, samples]) if self.frame_carry.size else samples
        n_frames = buf.size // WINDOW_SAMPLES
        rem = buf.size % WINDOW_SAMPLES
        self.frame_carry = (
            buf[n_frames * WINDOW_SAMPLES :].copy()
            if rem
            else np.zeros(0, dtype=np.float32)
        )

        finalized: List[FinalizedChunk] = []
        frame_ms = (WINDOW_SAMPLES / SAMPLE_RATE) * 1000.0  # 32ms
        min_silence_frames = max(4, int(self.cfg.vad_min_silence_ms / frame_ms))
        smart_max_silence_frames = max(
            min_silence_frames,
            int(self.cfg.vad_smart_max_silence_ms / frame_ms),
        )
        min_speech_frames = max(3, int(self.cfg.vad_min_speech_ms / frame_ms))
        soft_max_frames = int(self.cfg.vad_soft_utterance_s * 1000.0 / frame_ms)
        hard_max_frames = int(self.cfg.vad_max_utterance_s * 1000.0 / frame_ms)

        thresh_on = self.cfg.vad_threshold
        thresh_off = self.cfg.vad_threshold * 0.72

        for i in range(n_frames):
            frame = buf[i * WINDOW_SAMPLES : (i + 1) * WINDOW_SAMPLES]
            prob = self.vad.process_frame(frame)

            if not self.in_speech:
                self.pre_roll.append(frame)
                if prob >= thresh_on:
                    self.speech_onset_frames += 1
                    if self.speech_onset_frames >= 2:
                        self.in_speech = True
                        self.segment_id = str(uuid.uuid4())
                        pre_ms = len(self.pre_roll) * frame_ms
                        self.started_at = datetime.now(timezone.utc) - timedelta(milliseconds=pre_ms)
                        self.utterance_frames = list(self.pre_roll)
                        self.speech_frames = self.speech_onset_frames
                        self.silence_frames = 0
                        self.last_interim_at = time.monotonic()
                        self.last_interim_frames = 0
                        self.last_interim_text = ""
                else:
                    self.speech_onset_frames = 0
            else:
                self.utterance_frames.append(frame)
                if prob >= thresh_off:
                    self.speech_frames += 1
                    self.silence_frames = 0
                    self.last_turn_check_silence = 0
                    self.smart_turn_incomplete = False
                else:
                    self.silence_frames += 1

                total_frames = len(self.utterance_frames)
                raw_pause = self.silence_frames >= min_silence_frames
                natural_pause = raw_pause
                # Semantic end-of-turn check (Smart Turn v3): avoid chopping mid-thought on
                # Dutch SOV verb-final pauses! Only fires once acoustic silence >= min_silence_ms.
                if (
                    raw_pause
                    and self.smart_turn is not None
                    and self.smart_turn.available
                    and self.speech_frames >= min_speech_frames
                    and self.silence_frames < smart_max_silence_frames
                    and total_frames < hard_max_frames
                ):
                    if (
                        self.last_turn_check_silence == 0
                        or (self.silence_frames - self.last_turn_check_silence) >= 8
                    ):
                        self.last_turn_check_silence = self.silence_frames
                        clip = np.concatenate(self.utterance_frames)
                        is_done, _prob = self.smart_turn.is_turn_complete(
                            clip, threshold=self.cfg.smart_turn_threshold
                        )
                        self.smart_turn_incomplete = not is_done
                    if self.smart_turn_incomplete:
                        natural_pause = False

                # After ~3.8s, a tiny 160ms breath pause triggers clean finalization unless Smart Turn says incomplete.
                soft_pause = (
                    total_frames >= soft_max_frames
                    and self.silence_frames >= 5
                    and not self.smart_turn_incomplete
                )
                hard_cap = total_frames >= hard_max_frames

                if natural_pause or soft_pause or hard_cap:
                    is_forced = hard_cap and not natural_pause and not soft_pause
                    if self.speech_frames >= min_speech_frames and self.segment_id and self.started_at:
                        trim_tail = max(0, self.silence_frames - 4) if (natural_pause or soft_pause) else 0
                        keep = (
                            self.utterance_frames[: len(self.utterance_frames) - trim_tail]
                            if trim_tail
                            else self.utterance_frames
                        )
                        if keep:
                            finalized.append(
                                FinalizedChunk(
                                    segment_id=self.segment_id,
                                    started_at=self.started_at,
                                    audio=np.concatenate(keep),
                                    forced_cut=is_forced,
                                )
                            )
                    self.pre_roll.clear()
                    if is_forced and prob >= thresh_off:
                        # Speaker is still mid-sentence on hard_cap: roll IMMEDIATELY into the
                        # next utterance with 0 ms dropped frames and 0 ms VAD re-onset delay!
                        self.reset_utterance()
                        self.in_speech = True
                        self.segment_id = str(uuid.uuid4())
                        self.started_at = datetime.now(timezone.utc)
                        self.speech_frames = 1
                        self.last_interim_at = time.monotonic()
                    else:
                        self.reset_utterance()

        interim_snap: Optional[tuple[str, np.ndarray]] = None
        if self.in_speech and not self.interim_in_flight and self.segment_id:
            now = time.monotonic()
            total_frames = len(self.utterance_frames)
            elapsed_ms = (now - self.last_interim_at) * 1000.0
            new_frames = total_frames - self.last_interim_frames
            interval_ms = interim_interval_ms if interim_interval_ms is not None else self.cfg.interim_interval_ms
            if total_frames >= 16 and new_frames >= 8 and elapsed_ms >= interval_ms:
                self.last_interim_at = now
                self.last_interim_frames = total_frames
                interim_snap = (self.segment_id, np.concatenate(self.utterance_frames))

        return finalized, interim_snap

    def flush(self) -> Optional[FinalizedChunk]:
        carry = self.consume_carry_prefix()
        if self.in_speech and self.speech_frames >= 4 and self.segment_id and self.started_at and self.utterance_frames:
            audio = np.concatenate(self.utterance_frames)
            started = self.started_at
            if carry is not None:
                started = carry[0]
                audio = np.concatenate([carry[1], audio])
            out = FinalizedChunk(segment_id=self.segment_id, started_at=started, audio=audio, forced_cut=False)
            self.reset_utterance()
            return out
        self.reset_utterance()
        if carry is not None and carry[1].size >= 6400:
            return FinalizedChunk(segment_id=str(uuid.uuid4()), started_at=carry[0], audio=carry[1], forced_cut=False)
        return None


class StreamingPipeline:
    """Manages one active WebSocket transcription session."""

    def __init__(
        self,
        session_cfg: SessionConfig,
        server_cfg: ServerConfig,
        vad_model: SileroVadModel,
        whisper: SttEngine,
        speaker_store: SpeakerStore,
        embedder: SpeakerEmbedder,
        translator: LocalTranslator,
        send_json: Callable[[dict], Awaitable[None]],
        smart_turn: Optional[SmartTurnV3] = None,
        repairer: Optional[LiveTranscriptRepairer] = None,
    ):
        self.scfg = session_cfg
        self.scfg.allowed_languages = normalize_allowed_languages(session_cfg.allowed_languages)
        self.scfg.glossary_terms = filter_glossary_terms(session_cfg.glossary_terms, max_terms=30)
        self.scfg.context_terms = filter_glossary_terms(session_cfg.context_terms, max_terms=48)
        self.scfg.attendee_names = [str(n).strip() for n in session_cfg.attendee_names if str(n).strip()]
        self.cfg = server_cfg
        self.whisper = whisper
        self.translator = translator
        self.send_json = send_json
        self.smart_turn = smart_turn
        self.repairer = repairer

        self.echo = EchoBleedSuppressor(sample_rate=SAMPLE_RATE)
        self.tracker = SessionSpeakerTracker(
            session_id=session_cfg.session_id,
            store=speaker_store,
            embedder=embedder,
            cfg=server_cfg,
            audio_mode=session_cfg.audio_mode,
            attendee_names=self.scfg.attendee_names,
        )
        self.channels: Dict[str, ChannelTracker] = {}
        if session_cfg.channels == 2:
            self.channels["mic"] = ChannelTracker("mic", vad_model, server_cfg, smart_turn=smart_turn)
            self.channels["sys"] = ChannelTracker("sys", vad_model, server_cfg, smart_turn=smart_turn)
        else:
            self.channels["sys"] = ChannelTracker("sys", vad_model, server_cfg, smart_turn=smart_turn)

        self.recent_context: Deque[str] = deque(maxlen=6)
        # Cross-channel echo-bleed dedup history (Call mode):
        # stores up to 4 recent sys centroids so multi-speaker bleed from Speaker A isn't missed after Speaker B speaks.
        self._recent_sys_texts: Deque[Tuple[float, str, List[str]]] = deque(maxlen=16)
        self._recent_mic_emitted: Deque[Tuple[float, str, List[str]]] = deque(maxlen=12)
        self._last_sys_interim_words: Tuple[float, List[str]] = (0.0, [])
        self._recent_sys_embeddings: Deque[Tuple[float, np.ndarray]] = deque(maxlen=4)

        self._tasks: set[asyncio.Task] = set()
        self._channel_final_locks: Dict[str, asyncio.Lock] = {
            k: asyncio.Lock() for k in self.channels
        }
        self._closed = False
        now = time.monotonic()
        self.last_audio_at: float = now
        self.last_speech_at: float = now

    def update_config(self, msg: dict) -> None:
        if "translate" in msg:
            self.scfg.translate = bool(msg["translate"])
        if "target_language" in msg and msg["target_language"]:
            self.scfg.target_language = str(msg["target_language"])
        if "source_language" in msg and msg["source_language"]:
            self.scfg.source_language = str(msg["source_language"])
        if "audio_mode" in msg and msg["audio_mode"]:
            self.scfg.audio_mode = str(msg["audio_mode"])
            self.tracker.set_audio_mode(self.scfg.audio_mode)
        if "keywords" in msg and isinstance(msg["keywords"], list):
            self.scfg.keywords = [str(k) for k in msg["keywords"]]
        if "attendee_names" in msg and isinstance(msg["attendee_names"], list):
            self.scfg.attendee_names = [str(n).strip() for n in msg["attendee_names"] if str(n).strip()]
            self.tracker.set_attendee_names(self.scfg.attendee_names)
        if "glossary_terms" in msg and isinstance(msg["glossary_terms"], list):
            self.scfg.glossary_terms = filter_glossary_terms(msg["glossary_terms"], max_terms=30)
        if "context_terms" in msg and isinstance(msg["context_terms"], list):
            self.scfg.context_terms = filter_glossary_terms(msg["context_terms"], max_terms=48)
        if "auto_repair" in msg:
            self.scfg.auto_repair = bool(msg["auto_repair"])
        if "repair_denylist" in msg and isinstance(msg["repair_denylist"], list):
            self.scfg.repair_denylist = [x for x in msg["repair_denylist"] if isinstance(x, dict)]
        if "allowed_languages" in msg:
            raw_langs = msg.get("allowed_languages")
            self.scfg.allowed_languages = normalize_allowed_languages(
                raw_langs if isinstance(raw_langs, list) else []
            )
            if self.scfg.allowed_languages:
                allowed_set = set(self.scfg.allowed_languages)
                for ch in self.channels.values():
                    if ch.interim_lang_hint and ch.interim_lang_hint not in allowed_set:
                        ch.interim_lang_hint = None
                    if ch.prev_final_lang and ch.prev_final_lang not in allowed_set:
                        ch.prev_final_lang = None
        if "stt_model" in msg and msg["stt_model"]:
            self.scfg.stt_model = str(msg["stt_model"])
        elif "stt_preset" in msg and msg["stt_preset"]:
            self.scfg.stt_model = str(msg["stt_preset"])

    def _spawn(self, coro: Awaitable[None]) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _is_mic_text_bleed(self, text: str) -> bool:
        """Check if a mic transcription duplicates recent system audio (speaker bleed)."""
        if self.scfg.audio_mode != "call":
            return False
        words = normalize_words(text)
        if len(words) < 3:
            return False
        now = time.monotonic()
        # Check against recent finalized sys utterances (within 12s).
        combined_sys: List[str] = []
        for ts, _sid, sw in self._recent_sys_texts:
            if now - ts <= 12.0:
                if text_overlap_ratio(words, sw) >= 0.45:
                    return True
                combined_sys.extend(sw)
        # Also check against live sys interim (within 6s) and concatenated recent sys window.
        if now - self._last_sys_interim_words[0] <= 6.0:
            if text_overlap_ratio(words, self._last_sys_interim_words[1]) >= 0.45:
                return True
            combined_sys.extend(self._last_sys_interim_words[1])
        if combined_sys and text_overlap_ratio(words, combined_sys) >= 0.52:
            return True
        return False

    async def _retract_duplicate_mic_segments(self, sys_text: str) -> None:
        """If mic emitted speaker bleed slightly BEFORE sys finalized, retract that ghost mic segment."""
        if self.scfg.audio_mode != "call":
            return
        sys_words = normalize_words(sys_text)
        if len(sys_words) < 3:
            return
        now = time.monotonic()
        to_remove: List[str] = []
        kept: List[Tuple[float, str, List[str]]] = []
        for ts, mid, mw in self._recent_mic_emitted:
            if now - ts <= 12.0 and text_overlap_ratio(mw, sys_words) >= 0.45:
                to_remove.append(mid)
            else:
                kept.append((ts, mid, mw))
        self._recent_mic_emitted.clear()
        self._recent_mic_emitted.extend(kept)
        for mid in to_remove:
            logger.info("Retracting speaker-bleed mic segment %s (matched sys transcript)", mid)
            await self.send_json({"type": "retract", "segment_id": mid})

    async def ingest_pcm(self, pcm_bytes: bytes) -> None:
        if self._closed or not pcm_bytes:
            return
        self.last_audio_at = time.monotonic()
        n_int16 = len(pcm_bytes) // 2
        if n_int16 == 0:
            return
        raw = np.frombuffer(pcm_bytes[: n_int16 * 2], dtype=np.int16).astype(np.float32) / 32768.0

        if self.scfg.channels == 2:
            n_frames = raw.size // 2
            if n_frames == 0:
                return
            stereo = raw[: n_frames * 2].reshape(-1, 2)
            mic_raw = stereo[:, 0]
            sys_raw = stereo[:, 1]
            # Process sys first so echo gate sees up-to-the-frame sys VAD activity!
            await self._process_channel("sys", sys_raw)
            sys_active = self.channels["sys"].in_speech
            mic_clean = (
                self.echo.process(mic_raw, sys_raw, sys_vad_active=sys_active)
                if self.scfg.audio_mode == "call"
                else mic_raw
            )
            await self._process_channel("mic", mic_clean)
        else:
            await self._process_channel("sys", raw)

    async def _process_channel(self, ch_name: str, samples: np.ndarray) -> None:
        ch = self.channels[ch_name]
        interval_ms = max(self.cfg.interim_interval_ms, self.whisper.active_preset.interim_interval_ms)
        finalized, interim_snap = ch.ingest(samples, interim_interval_ms=interval_ms)

        if ch.in_speech or finalized:
            self.last_speech_at = time.monotonic()

        for chunk in finalized:
            self._spawn(self._finalize_utterance(ch_name, chunk))

        if interim_snap is not None:
            # Skip mic interims while echo gate actively detects speaker bleed!
            if ch_name == "mic" and self.scfg.audio_mode == "call" and self.echo.bleed_active:
                return
            seg_id, audio = interim_snap
            ch.interim_in_flight = True
            self._spawn(self._run_interim(ch_name, seg_id, audio))

    async def flush_all(self) -> None:
        for ch_name, ch in self.channels.items():
            flushed = ch.flush()
            if flushed is not None:
                await self._finalize_utterance(ch_name, flushed)
        # Wait briefly for any in-flight finalizations/translations so Stop never drops the last sentence.
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=15.0)

    async def close(self) -> None:
        self._closed = True
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def apply_profile_update(self, cluster_id: str, profile: SpeakerProfile) -> None:
        evt = self.tracker.apply_profile_assignment(cluster_id, profile)
        if evt and not self._closed:
            await self.send_json(evt)

    async def apply_segment_split(self, segment_ids: List[str], profile: SpeakerProfile) -> str:
        new_cid, evts = self.tracker.split_segments_to_profile(segment_ids, profile)
        if not self._closed:
            for evt in evts:
                await self.send_json(evt)
        return new_cid

    def _stt_keywords(self) -> List[str]:
        """Combine user keywords with cautiously filtered acronyms/proper nouns from glossary_terms."""
        merged = list(self.scfg.keywords)
        seen = {k.strip().lower() for k in merged if k.strip()}
        for term in self.scfg.glossary_terms[:16]:
            # Only feed Whisper multi-char capitalized/acronym terms to avoid WER regressions.
            if len(term) >= 3 and any(ch.isupper() for ch in term) and term.lower() not in seen:
                merged.append(term)
                seen.add(term.lower())
        return merged[:40]

    async def _run_interim(self, ch_name: str, seg_id: str, audio: np.ndarray) -> None:
        ch = self.channels[ch_name]
        try:
            if self._closed or ch.segment_id != seg_id:
                return
            # Prepend carried sentence tail if any so live preview reads continuously!
            full_audio = (
                np.concatenate([ch.carry_prefix[1], audio])
                if ch.carry_prefix is not None
                else audio
            )
            lang_hint = ch.interim_lang_hint or ch.prev_final_lang
            res = await asyncio.to_thread(
                self.whisper.transcribe_interim,
                full_audio,
                self.scfg.source_language,
                self._stt_keywords(),
                ch.prev_final_text,
                lang_hint,
                lambda: self._closed or ch.segment_id != seg_id,
                self.scfg.allowed_languages,
            )
            if res is None or self._closed or ch.segment_id != seg_id or not res.text:
                return

            if (
                self.scfg.source_language.strip().lower() in ("auto", "multi", "")
                and res.language
                and res.language_probability >= 0.85
            ):
                ch.interim_lang_hint = res.language

            if ch_name == "sys":
                self._last_sys_interim_words = (time.monotonic(), normalize_words(res.text))
            elif ch_name == "mic" and self._is_mic_text_bleed(res.text):
                return

            stable = longest_common_word_prefix(ch.last_interim_text, res.text)
            ch.last_interim_text = res.text

            prev = self.tracker._last_by_channel.get(ch_name)
            if prev and (time.monotonic() - prev[0]) < 7.0:
                speaker = prev[1].speaker
                color = prev[1].speaker_color
                is_self = prev[1].is_self
            else:
                is_self = self.scfg.audio_mode == "call" and ch_name == "mic"
                speaker = "You" if is_self else None
                color = None
                if is_self:
                    self_prof = self.tracker.store.get_self_profile()
                    if self_prof:
                        speaker = self_prof.name
                        color = self_prof.color

            await self.send_json(
                {
                    "type": "interim",
                    "segment_id": seg_id,
                    "channel": ch_name,
                    "text": res.text,
                    "stable_text": stable,
                    "language": res.language,
                    "speaker": speaker,
                    "speaker_color": color,
                    "is_self": is_self,
                    "stt_ms": res.elapsed_ms,
                }
            )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Interim error on %s: %s", ch_name, exc)
        finally:
            # Stamp completion time so slow models respect full cooldown instead of 100%-saturating GPU.
            ch.last_interim_at = time.monotonic()
            ch.interim_in_flight = False

    async def _finalize_utterance(self, ch_name: str, chunk: FinalizedChunk) -> None:
        async with self._channel_final_locks[ch_name]:
            try:
                ch = self.channels[ch_name]
                audio = chunk.audio
                started_at = chunk.started_at
                seg_id = chunk.segment_id

                # Prepend any leftover sentence tail carried from the previous forced cut.
                carry = ch.consume_carry_prefix()
                if carry is not None:
                    started_at = carry[0]
                    audio = np.concatenate([carry[1], audio])

                dur_s = float(audio.size) / SAMPLE_RATE
                allow_wt = self.whisper.active_preset.allow_word_timestamps

                stt_kw = self._stt_keywords()
                # 1. Forced continuous-speech split: overlap STT + WeSpeaker concurrently!
                #    Use word timestamps only on fast/OOM-safe presets (Parakeet & Turbo).
                if chunk.forced_cut and dur_s >= 4.0:
                    whisper_task = asyncio.to_thread(
                        self.whisper.transcribe_final,
                        audio,
                        self.scfg.source_language,
                        stt_kw,
                        ch.prev_final_text,
                        allow_wt,
                        ch.prev_final_lang,
                        self.scfg.allowed_languages,
                    )
                    embed_task = asyncio.to_thread(
                        self.tracker.embedder.extract,
                        audio,
                        True,
                        self.cfg.speaker_min_voiced_s,
                    )
                    res, precomputed_emb = await asyncio.gather(whisper_task, embed_task)
                    if not res.text:
                        return
                    split_idx = find_sentence_split(res.words, dur_s, allow_word_fallback=True) if allow_wt else None
                    if split_idx is not None:
                        emit_words = res.words[:split_idx]
                        tail_words = res.words[split_idx:]
                        emit_text = "".join(w.word for w in emit_words).strip()
                        # Keep a generous 100ms pre-word safety margin so DTW timestamp jitter
                        # never clips the onset of tail_words[0]; strip_leading_overlap removes
                        # any boundary word if it repeats.
                        cut_t = max(1.2, min(dur_s - 0.35, tail_words[0].start - 0.10))
                        cut_sample = int(cut_t * SAMPLE_RATE)
                        ch.set_carry_prefix(
                            started_at + timedelta(seconds=cut_sample / SAMPLE_RATE),
                            audio[cut_sample:],
                        )
                        if emit_text:
                            await self._emit_final_segment(
                                ch_name,
                                seg_id,
                                started_at,
                                audio[:cut_sample],
                                emit_text,
                                res.language,
                                res.elapsed_ms,
                                precomputed_emb=precomputed_emb if cut_t >= dur_s * 0.65 else None,
                                had_carry=carry is not None,
                                words=res.words[:split_idx],
                                avg_logprob=res.avg_logprob,
                                confidence_source=res.confidence_source,
                            )
                        return
                    await self._emit_final_segment(
                        ch_name,
                        seg_id,
                        started_at,
                        audio,
                        res.text,
                        res.language,
                        res.elapsed_ms,
                        precomputed_emb=precomputed_emb,
                        had_carry=carry is not None,
                        words=res.words,
                        avg_logprob=res.avg_logprob,
                        confidence_source=res.confidence_source,
                    )
                    return

                # 2. Long multi-speaker candidate (>= 5.5s): run STT and fast 2-half speaker-split
                #    CONCURRENTLY so speaker-change detection adds 0 ms pre-STT latency!
                check_split = (
                    dur_s >= 5.5
                    and allow_wt
                    and (
                        not (self.scfg.audio_mode == "call" and ch_name == "mic")
                        or self.tracker.mic_has_other_speakers
                    )
                )
                if check_split:
                    whisper_task = asyncio.to_thread(
                        self.whisper.transcribe_final,
                        audio,
                        self.scfg.source_language,
                        stt_kw,
                        ch.prev_final_text,
                        True,
                        ch.prev_final_lang,
                        self.scfg.allowed_languages,
                    )
                    split_task = asyncio.to_thread(self.tracker.analyze_speaker_split, audio)
                    res, (split_t, merged_emb) = await asyncio.gather(whisper_task, split_task)
                    if not res.text:
                        return
                    if split_t is not None and res.words:
                        first_words = [w for w in res.words if (w.start + w.end) * 0.5 < split_t]
                        second_words = [w for w in res.words if (w.start + w.end) * 0.5 >= split_t]
                        if first_words and second_words:
                            cut_sample = int(second_words[0].start * SAMPLE_RATE)
                            cut_sample = max(
                                int(1.2 * SAMPLE_RATE),
                                min(audio.size - int(1.2 * SAMPLE_RATE), cut_sample),
                            )
                            parts = [
                                (
                                    seg_id,
                                    started_at,
                                    audio[:cut_sample],
                                    "".join(w.word for w in first_words).strip(),
                                ),
                                (
                                    str(uuid.uuid4()),
                                    started_at + timedelta(seconds=cut_sample / SAMPLE_RATE),
                                    audio[cut_sample:],
                                    "".join(w.word for w in second_words).strip(),
                                ),
                            ]
                            for p_id, p_start, p_audio, p_text in parts:
                                if p_text:
                                    p_words = first_words if p_id == seg_id else second_words
                                    await self._emit_final_segment(
                                        ch_name,
                                        p_id,
                                        p_start,
                                        p_audio,
                                        p_text,
                                        res.language,
                                        res.elapsed_ms,
                                        words=p_words,
                                        avg_logprob=res.avg_logprob,
                                        confidence_source=res.confidence_source,
                                    )
                            return
                    await self._emit_final_segment(
                        ch_name,
                        seg_id,
                        started_at,
                        audio,
                        res.text,
                        res.language,
                        res.elapsed_ms,
                        precomputed_emb=merged_emb,
                        had_carry=carry is not None,
                        words=res.words,
                        avg_logprob=res.avg_logprob,
                        confidence_source=res.confidence_source,
                    )
                    return

                # 3. Normal utterance finalization — run STT and CPU WeSpeaker CONCURRENTLY!
                # Enable word timestamps/logprobs on finals for fast presets (whisper-turbo DTW + parakeet-v3 TDT);
                # whisper-large-v3 keeps allow_wt=False and uses free segment avg_logprob.
                whisper_task = asyncio.to_thread(
                    self.whisper.transcribe_final,
                    audio,
                    self.scfg.source_language,
                    stt_kw,
                    ch.prev_final_text,
                    allow_wt,
                    ch.prev_final_lang,
                    self.scfg.allowed_languages,
                )
                embed_task = asyncio.to_thread(
                    self.tracker.embedder.extract,
                    audio,
                    True,
                    self.cfg.speaker_min_voiced_s,
                )
                res, precomputed_emb = await asyncio.gather(whisper_task, embed_task)
                if not res.text:
                    return
                await self._emit_final_segment(
                    ch_name,
                    seg_id,
                    started_at,
                    audio,
                    res.text,
                    res.language,
                    res.elapsed_ms,
                    precomputed_emb=precomputed_emb,
                    had_carry=carry is not None,
                    words=res.words,
                    avg_logprob=res.avg_logprob,
                    confidence_source=res.confidence_source,
                )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.exception("Finalization failed on %s: %s", ch_name, exc)
                if not self._closed:
                    await self.send_json({"type": "error", "message": f"transcription error: {exc}"})

    async def _emit_final_segment(
        self,
        ch_name: str,
        seg_id: str,
        started_at: datetime,
        audio: np.ndarray,
        text: str,
        language: str,
        stt_ms: int,
        precomputed_emb: Optional[Tuple[Optional[np.ndarray], float]] = None,
        had_carry: bool = False,
        words: Optional[List[WordTiming]] = None,
        avg_logprob: Optional[float] = None,
        confidence_source: str = "segment_only",
    ) -> None:
        if self._closed:
            return

        ch = self.channels[ch_name]
        if had_carry and ch.prev_final_text:
            text = strip_leading_overlap(ch.prev_final_text, text)
            if not text:
                return

        # Cross-channel echo bleed safety net (Layer 2: semantic/text dedup + Layer 3: voiceprint match).
        if ch_name == "mic" and self.scfg.audio_mode == "call":
            if self._is_mic_text_bleed(text):
                logger.info("Dropped mic speaker-bleed duplicate: %s", text[:60])
                return
            now = time.monotonic()
            recent_embs = [
                emb for ts, emb in self._recent_sys_embeddings
                if (now - ts) <= 6.0 or (self.echo._sys_recent_active_ms > 0.0 and (now - ts) <= 12.0)
            ]
            # Only treat mic speech as speaker bleed by voiceprint when `sys` actually had
            # recent audio activity — never drop an in-room colleague after `sys` goes silent!
            if recent_embs:
                if precomputed_emb is not None:
                    mic_emb, _ = precomputed_emb
                else:
                    mic_emb, _ = await asyncio.to_thread(
                        self.tracker.embedder.extract, audio, True, 0.75
                    )
                    precomputed_emb = (mic_emb, float(audio.size) / SAMPLE_RATE)
                if mic_emb is not None:
                    sys_sim = max(float(np.dot(mic_emb, s_emb)) for s_emb in recent_embs)
                    self_prof = self.tracker.store.get_self_profile()
                    self_sim = self_prof.score(mic_emb) if self_prof else 0.0
                    if sys_sim >= 0.48 and sys_sim > self_sim + 0.08:
                        logger.info(
                            "Dropped mic speaker-bleed by voiceprint (sys_sim=%.3f, self_sim=%.3f): %s",
                            sys_sim,
                            self_sim,
                            text[:60],
                        )
                        return

        ch = self.channels[ch_name]
        ch.prev_final_text = text
        if language:
            ch.prev_final_lang = language

        match, retro_updates = await asyncio.to_thread(
            self.tracker.identify, seg_id, ch_name, audio, precomputed_emb
        )

        # Record sys text & voiceprint for echo bleed detection; retract any earlier bleed mic segments.
        now = time.monotonic()
        if ch_name == "sys":
            self._recent_sys_texts.append((now, seg_id, normalize_words(text)))
            cl = self.tracker._clusters.get(match.speaker_cluster_id)
            if cl is not None:
                self._recent_sys_embeddings.append((now, cl.centroid.copy()))
            await self._retract_duplicate_mic_segments(text)
        elif ch_name == "mic":
            self._recent_mic_emitted.append((now, seg_id, normalize_words(text)))

        needs_translation = (
            self.scfg.translate
            and needs_mixed_language_translation(text, language, self.scfg.target_language)
        )
        duration_ms = int((audio.size / SAMPLE_RATE) * 1000)

        words_payload = [
            {
                "w": w.word.strip(),
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "p": round(float(w.probability), 3),
            }
            for w in (words or [])
            if w.word and w.word.strip()
        ]
        payload = {
            "type": "final",
            "segment_id": seg_id,
            "channel": ch_name,
            "started_at": started_at.isoformat(),
            "duration_ms": duration_ms,
            "text": text,
            "language": language,
            "speaker": match.speaker,
            "speaker_profile_id": match.speaker_profile_id,
            "speaker_cluster_id": match.speaker_cluster_id,
            "speaker_color": match.speaker_color,
            "speaker_confidence": match.confidence,
            "is_self": match.is_self,
            "needs_translation": needs_translation,
            "stt_ms": stt_ms,
            "words": words_payload,
            "avg_logprob": avg_logprob,
            "confidence_source": confidence_source,
        }
        await self.send_json(payload)

        for retro_update in retro_updates:
            await self.send_json(retro_update)

        ctx_snapshot = list(self.recent_context)
        self.recent_context.append(f"{match.speaker}: {text}")

        if needs_translation:
            self._spawn(
                self._translate_and_emit(
                    seg_id=seg_id,
                    text=text,
                    language=language,
                    target_language=self.scfg.target_language,
                    speaker=match.speaker,
                    context_lines=ctx_snapshot,
                )
            )

        if self.scfg.auto_repair and self.cfg.auto_repair_enabled and self.repairer is not None:
            self._spawn(
                self._repair_and_emit(
                    seg_id=seg_id,
                    raw_text=text,
                    words=words_payload,
                    avg_logprob=avg_logprob,
                    confidence_source=confidence_source,
                    language=language,
                    speaker=match.speaker,
                    context_lines=ctx_snapshot,
                )
            )

    async def _repair_and_emit(
        self,
        *,
        seg_id: str,
        raw_text: str,
        words: List[dict],
        avg_logprob: Optional[float],
        confidence_source: str,
        language: str,
        speaker: str,
        context_lines: List[str],
    ) -> None:
        try:
            assert self.repairer is not None
            result = await self.repairer.repair_segment(
                raw_text=raw_text,
                words=words,
                avg_logprob=avg_logprob,
                confidence_source=confidence_source,
                context_terms=self.scfg.context_terms,
                glossary_terms=self.scfg.glossary_terms,
                attendee_names=self.scfg.attendee_names,
                prev_lines=context_lines[-2:],
                denylist=self.scfg.repair_denylist,
                use_llm=True,
            )
            if self._closed:
                return
            edits = result.get("edits") or []
            repaired_text = str(result.get("repaired_text") or raw_text)
            needs_agent = bool(result.get("needs_agent_lookup", False))
            flagged = list(result.get("flagged_spans") or [])
            if not edits and not needs_agent:
                return

            # Stage 4: closed-loop promotion of high-confidence context-verified fixes into live glossary.
            if edits:
                ctx_low = {
                    t.lower()
                    for t in (
                        *self.scfg.context_terms,
                        *self.scfg.glossary_terms,
                        *self.scfg.attendee_names,
                    )
                    if t
                }
                existing_gloss_low = {g.lower() for g in self.scfg.glossary_terms}
                for ed in edits:
                    if should_promote_to_glossary(ed, ctx_low):
                        to_term = str(ed.get("to") or "").strip()
                        if to_term and to_term.lower() not in existing_gloss_low and len(self.scfg.glossary_terms) < 30:
                            self.scfg.glossary_terms.append(to_term)
                            existing_gloss_low.add(to_term.lower())

            repaired_english: Optional[str] = None
            text_changed = bool(edits) and repaired_text.strip().lower() != raw_text.strip().lower()
            router = getattr(self.translator, "router", None)
            queue_busy = bool(router is not None and getattr(router, "has_high_priority_active", lambda: False)())
            if (
                text_changed
                and not queue_busy
                and self.scfg.translate
                and needs_mixed_language_translation(repaired_text, language, self.scfg.target_language)
            ):
                try:
                    repaired_english, _ms = await self.translator.translate_segment(
                        text=repaired_text,
                        target_language=self.scfg.target_language,
                        detected_language=language,
                        context_lines=context_lines,
                        speaker=speaker,
                        glossary_terms=self.scfg.glossary_terms,
                    )
                except Exception:
                    repaired_english = None

            if not self._closed:
                msg = {
                    "type": "segment_repaired",
                    "segment_id": seg_id,
                    "edits": edits,
                    "repaired_text": repaired_text,
                    "needs_agent_lookup": needs_agent,
                    "flagged_spans": flagged,
                }
                # Omit `english` unless we actually produced a non-empty re-translation
                # so existing translations are never wiped to null.
                if repaired_english and repaired_english.strip():
                    msg["english"] = repaired_english
                await self.send_json(msg)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Live repair error for %s: %s", seg_id, exc)

    async def _translate_and_emit(
        self,
        seg_id: str,
        text: str,
        language: str,
        target_language: str,
        speaker: str,
        context_lines: List[str],
    ) -> None:
        try:
            translated, llm_ms = await self.translator.translate_segment(
                text=text,
                target_language=target_language,
                detected_language=language,
                context_lines=context_lines,
                speaker=speaker,
                glossary_terms=self.scfg.glossary_terms,
            )
            if not self._closed:
                await self.send_json(
                    {
                        "type": "translated",
                        "segment_id": seg_id,
                        "translation": translated,
                        "llm_ms": llm_ms,
                    }
                )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("Translation error for %s: %s", seg_id, err_msg)
            if not self._closed:
                await self.send_json(
                    {
                        "type": "translated",
                        "segment_id": seg_id,
                        "translation": None,
                        "error": err_msg,
                    }
                )
