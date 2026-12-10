"""Real-time dual-channel streaming pipeline: Echo suppression -> Silero VAD -> Whisper GPU -> WeSpeaker -> Local LLM."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Deque, Dict, List, Optional

import numpy as np

from .config import ServerConfig
from .echo import EchoBleedSuppressor
from .speakers import SpeakerEmbedder, SpeakerProfile, SpeakerStore, SessionSpeakerTracker
from .stt import WhisperEngine
from .translator import LocalTranslator, languages_match
from .vad import SAMPLE_RATE, WINDOW_SAMPLES, SileroVadModel, VadStream

logger = logging.getLogger("dutchie.pipeline")

PRE_ROLL_FRAMES = 9  # 9 * 32ms = 288ms pre-roll so word onsets are never clipped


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


def longest_common_word_prefix(prev_text: str, curr_text: str) -> str:
    """LocalAgreement-2 helper: return stable prefix of words confirmed across consecutive interims."""
    a = prev_text.split()
    b = curr_text.split()
    out: List[str] = []
    for wa, wb in zip(a, b):
        if wa.strip(".,!?;:\"'").lower() == wb.strip(".,!?;:\"'").lower():
            out.append(wb)
        else:
            break
    return " ".join(out)


class ChannelTracker:
    """Streaming VAD + utterance segmentation state for one audio channel (mic or sys)."""

    def __init__(self, name: str, vad_model: SileroVadModel, cfg: ServerConfig):
        self.name = name
        self.cfg = cfg
        self.vad: VadStream = vad_model.create_stream()
        self.frame_carry = np.zeros(0, dtype=np.float32)
        self.pre_roll: Deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        self.in_speech = False
        self.speech_onset_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.utterance_frames: List[np.ndarray] = []
        self.segment_id: Optional[str] = None
        self.started_at: Optional[datetime] = None
        self.last_interim_at: float = 0.0
        self.last_interim_frames: int = 0
        self.last_interim_text: str = ""
        self.interim_in_flight: bool = False
        self.prev_final_text: str = ""

    def reset_utterance(self) -> None:
        self.in_speech = False
        self.speech_onset_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.utterance_frames.clear()
        self.segment_id = None
        self.started_at = None
        self.last_interim_at = 0.0
        self.last_interim_frames = 0
        self.last_interim_text = ""

    def ingest(
        self,
        samples: np.ndarray,
    ) -> tuple[List[tuple[str, datetime, np.ndarray]], Optional[tuple[str, np.ndarray]]]:
        """Feed float32 samples; returns (list_of_finalized_utterances, optional_interim_snapshot)."""
        if samples.size == 0:
            return [], None

        buf = np.concatenate([self.frame_carry, samples]) if self.frame_carry.size else samples
        n_frames = buf.size // WINDOW_SAMPLES
        rem = buf.size % WINDOW_SAMPLES
        self.frame_carry = buf[n_frames * WINDOW_SAMPLES :].copy() if rem else np.zeros(0, dtype=np.float32)

        finalized: List[tuple[str, datetime, np.ndarray]] = []
        frame_ms = (WINDOW_SAMPLES / SAMPLE_RATE) * 1000.0  # 32ms
        min_silence_frames = max(4, int(self.cfg.vad_min_silence_ms / frame_ms))
        min_speech_frames = max(3, int(self.cfg.vad_min_speech_ms / frame_ms))
        soft_max_frames = int((self.cfg.vad_max_utterance_s * 0.72) * 1000.0 / frame_ms)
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
                else:
                    self.silence_frames += 1

                total_frames = len(self.utterance_frames)
                # Finalize on natural pause, soft clause pause after ~8.5s, or hard ceiling at 12s.
                should_finalize = (
                    self.silence_frames >= min_silence_frames
                    or (total_frames >= soft_max_frames and self.silence_frames >= 6)
                    or total_frames >= hard_max_frames
                )
                if should_finalize:
                    if self.speech_frames >= min_speech_frames and self.segment_id and self.started_at:
                        # Trim excess trailing silence while keeping ~120ms (4 frames) for clean word release.
                        trim_tail = max(0, self.silence_frames - 4)
                        keep = self.utterance_frames[: len(self.utterance_frames) - trim_tail] if trim_tail else self.utterance_frames
                        if keep:
                            finalized.append((self.segment_id, self.started_at, np.concatenate(keep)))
                    self.pre_roll.clear()
                    self.reset_utterance()

        # Check whether to emit a live interim preview snapshot.
        interim_snap: Optional[tuple[str, np.ndarray]] = None
        if self.in_speech and not self.interim_in_flight and self.segment_id:
            now = time.monotonic()
            total_frames = len(self.utterance_frames)
            elapsed_ms = (now - self.last_interim_at) * 1000.0
            new_frames = total_frames - self.last_interim_frames
            # Trigger interim once we have >= 550ms audio and >= 350ms since last interim.
            if total_frames >= 18 and new_frames >= 8 and elapsed_ms >= self.cfg.interim_interval_ms:
                self.last_interim_at = now
                self.last_interim_frames = total_frames
                interim_snap = (self.segment_id, np.concatenate(self.utterance_frames))

        return finalized, interim_snap

    def flush(self) -> Optional[tuple[str, datetime, np.ndarray]]:
        """Force-finalize any active speech buffer (on pause/stop)."""
        if self.in_speech and self.speech_frames >= 4 and self.segment_id and self.started_at and self.utterance_frames:
            out = (self.segment_id, self.started_at, np.concatenate(self.utterance_frames))
            self.reset_utterance()
            return out
        self.reset_utterance()
        return None


class StreamingPipeline:
    """Manages one active WebSocket transcription session."""

    def __init__(
        self,
        session_cfg: SessionConfig,
        server_cfg: ServerConfig,
        vad_model: SileroVadModel,
        whisper: WhisperEngine,
        speaker_store: SpeakerStore,
        embedder: SpeakerEmbedder,
        translator: LocalTranslator,
        send_json: Callable[[dict], Awaitable[None]],
    ):
        self.scfg = session_cfg
        self.cfg = server_cfg
        self.whisper = whisper
        self.translator = translator
        self.send_json = send_json

        self.echo = EchoBleedSuppressor(sample_rate=SAMPLE_RATE)
        self.tracker = SessionSpeakerTracker(
            session_id=session_cfg.session_id,
            store=speaker_store,
            embedder=embedder,
            cfg=server_cfg,
            audio_mode=session_cfg.audio_mode,
        )
        self.channels: Dict[str, ChannelTracker] = {}
        if session_cfg.channels == 2:
            self.channels["mic"] = ChannelTracker("mic", vad_model, server_cfg)
            self.channels["sys"] = ChannelTracker("sys", vad_model, server_cfg)
        else:
            self.channels["sys"] = ChannelTracker("sys", vad_model, server_cfg)

        self.recent_context: Deque[str] = deque(maxlen=6)
        self._tasks: set[asyncio.Task] = set()
        self._channel_final_locks: Dict[str, asyncio.Lock] = {
            k: asyncio.Lock() for k in self.channels
        }
        self._closed = False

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

    def _spawn(self, coro: Awaitable[None]) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def ingest_pcm(self, pcm_bytes: bytes) -> None:
        if self._closed or not pcm_bytes:
            return
        # Ensure aligned Int16 bytes.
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
            # Suppress speaker bleed from sys -> mic in Call mode.
            mic_clean = (
                self.echo.process(mic_raw, sys_raw)
                if self.scfg.audio_mode == "call"
                else mic_raw
            )
            await self._process_channel("mic", mic_clean)
            await self._process_channel("sys", sys_raw)
        else:
            await self._process_channel("sys", raw)

    async def _process_channel(self, ch_name: str, samples: np.ndarray) -> None:
        ch = self.channels[ch_name]
        finalized, interim_snap = ch.ingest(samples)

        for seg_id, started_at, audio in finalized:
            self._spawn(self._finalize_utterance(ch_name, seg_id, started_at, audio))

        if interim_snap is not None:
            seg_id, audio = interim_snap
            ch.interim_in_flight = True
            self._spawn(self._run_interim(ch_name, seg_id, audio))

    async def flush_all(self) -> None:
        for ch_name, ch in self.channels.items():
            flushed = ch.flush()
            if flushed is not None:
                seg_id, started_at, audio = flushed
                await self._finalize_utterance(ch_name, seg_id, started_at, audio)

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

    async def _run_interim(self, ch_name: str, seg_id: str, audio: np.ndarray) -> None:
        ch = self.channels[ch_name]
        try:
            res = await asyncio.to_thread(
                self.whisper.transcribe_interim,
                audio,
                self.scfg.source_language,
                self.scfg.keywords,
                ch.prev_final_text,
            )
            # Only emit if this utterance is still active!
            if self._closed or ch.segment_id != seg_id or not res.text:
                return
            stable = longest_common_word_prefix(ch.last_interim_text, res.text)
            ch.last_interim_text = res.text

            # Best-effort speaker hint for live preview.
            speaker = "You" if (self.scfg.audio_mode == "call" and ch_name == "mic") else None
            color = None
            is_self = self.scfg.audio_mode == "call" and ch_name == "mic"
            if is_self:
                self_prof = self.tracker.store.get_self_profile()
                if self_prof:
                    speaker = self_prof.name
                    color = self_prof.color
            else:
                prev = self.tracker._last_by_channel.get(ch_name)
                if prev and (time.monotonic() - prev[0]) < 5.0:
                    speaker = prev[1].speaker
                    color = prev[1].speaker_color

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
                }
            )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Interim error on %s: %s", ch_name, exc)
        finally:
            ch.interim_in_flight = False

    async def _finalize_utterance(
        self,
        ch_name: str,
        seg_id: str,
        started_at: datetime,
        audio: np.ndarray,
    ) -> None:
        # Serialize finalizations per channel so segments stay strictly ordered.
        async with self._channel_final_locks[ch_name]:
            try:
                ch = self.channels[ch_name]
                dur_s = float(audio.size) / SAMPLE_RATE
                check_split = (
                    dur_s >= 4.8
                    and not (self.scfg.audio_mode == "call" and ch_name == "mic")
                )

                split_t: Optional[float] = None
                if check_split:
                    split_t = await asyncio.to_thread(self.tracker.find_speaker_split_time, audio)

                if split_t is not None:
                    # Run beam decode with word timestamps so we split cleanly at word boundaries.
                    res = await asyncio.to_thread(
                        self.whisper.transcribe_final,
                        audio,
                        self.scfg.source_language,
                        self.scfg.keywords,
                        ch.prev_final_text,
                        True,
                    )
                    if not res.text:
                        return
                    first_words = [w for w in res.words if (w.start + w.end) * 0.5 < split_t]
                    second_words = [w for w in res.words if (w.start + w.end) * 0.5 >= split_t]
                    if first_words and second_words:
                        cut_sample = int(second_words[0].start * SAMPLE_RATE)
                        cut_sample = max(int(1.2 * SAMPLE_RATE), min(audio.size - int(1.2 * SAMPLE_RATE), cut_sample))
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
                                await self._emit_final_segment(
                                    ch_name, p_id, p_start, p_audio, p_text, res.language, res.elapsed_ms
                                )
                        return
                    else:
                        await self._emit_final_segment(
                            ch_name, seg_id, started_at, audio, res.text, res.language, res.elapsed_ms
                        )
                        return

                res = await asyncio.to_thread(
                    self.whisper.transcribe_final,
                    audio,
                    self.scfg.source_language,
                    self.scfg.keywords,
                    ch.prev_final_text,
                    False,
                )
                if not res.text:
                    return
                await self._emit_final_segment(
                    ch_name, seg_id, started_at, audio, res.text, res.language, res.elapsed_ms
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
    ) -> None:
        if self._closed:
            return
        ch = self.channels[ch_name]
        ch.prev_final_text = text

        match, retro_update = await asyncio.to_thread(
            self.tracker.identify, seg_id, ch_name, audio
        )

        needs_translation = (
            self.scfg.translate
            and not languages_match(language, self.scfg.target_language)
        )
        duration_ms = int((audio.size / SAMPLE_RATE) * 1000)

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
        }
        await self.send_json(payload)

        if retro_update is not None:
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
            logger.warning("Translation error for %s: %s", seg_id, exc)
            if not self._closed:
                await self.send_json(
                    {
                        "type": "translated",
                        "segment_id": seg_id,
                        "translation": None,
                        "error": str(exc),
                    }
                )
