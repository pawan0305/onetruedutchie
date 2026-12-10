"""Speaker detection, voice fingerprinting (WeSpeaker ResNet34-LM ONNX), and persistent SQLite voiceprint store.

Runs 100% on CPU (~15–25 ms per utterance via AVX-512) so 0 MiB of RTX 3050 VRAM is consumed.
Stores compact 256-dim L2-normalized voiceprint vectors (never raw audio) in SQLite so speakers
enrolled or named in any meeting are automatically recognized in all future meetings.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from .config import ServerConfig
from .vad import SileroVadModel

logger = logging.getLogger("dutchie.speakers")

WESPEAKER_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx",
]

# Curated accessible dark-mode speaker palette.
SPEAKER_PALETTE = [
    "#58b8ff",  # sky blue
    "#f4a261",  # warm amber
    "#52d1a0",  # mint emerald
    "#c084fc",  # soft violet
    "#fb7185",  # coral rose
    "#facc15",  # sunlit gold
    "#38bdf8",  # cyan
    "#a3e635",  # lime
    "#fb923c",  # tangerine
    "#e879f9",  # orchid
]

SELF_COLOR = "#34d399"  # crisp emerald for "You"
MAX_EXEMPLARS = 24
EMBEDDING_DIM = 256


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return v
    return v / norm


def ensure_wespeaker_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 10_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.tmp")
    last_err: Exception | None = None
    for url in WESPEAKER_URLS:
        try:
            logger.info("Downloading WeSpeaker ResNet34-LM model from %s", url)
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 10_000_000:
                tmp.replace(path)
                return path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading WeSpeaker from %s: %s", url, exc)
    raise RuntimeError(f"Could not download WeSpeaker model: {last_err}")


def compute_fbank(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compute exact Kaldi 80-dim log-mel filterbanks expected by WeSpeaker ResNet34-LM."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = float(sample_rate)
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.window_type = "hamming"
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0

    # WeSpeaker/Kaldi expects int16-scale PCM amplitudes ([-32768, 32767]).
    scaled = np.asarray(audio, dtype=np.float32) * 32768.0
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(float(sample_rate), scaled.tolist())
    fbank.input_finished()

    num_frames = fbank.num_frames_ready
    if num_frames < 10:
        return np.zeros((0, 80), dtype=np.float32)
    feats = np.stack([fbank.get_frame(i) for i in range(num_frames)], axis=0).astype(np.float32)
    # Utterance-level cepstral mean normalization (CMN), exact WeSpeaker convention.
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


class SpeakerEmbedder:
    """Thread-safe ONNX WeSpeaker ResNet34-LM voiceprint extractor."""

    def __init__(self, model_path: Path, vad: SileroVadModel):
        ensure_wespeaker_model(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.vad = vad
        self._lock = threading.Lock()
        logger.info("Loaded WeSpeaker ResNet34-LM ONNX from %s (input=%s)", model_path, self.input_name)

    def extract(
        self,
        audio: np.ndarray,
        strip_silence: bool = True,
        min_voiced_s: float = 0.70,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Extract L2-normalized 256-dim voiceprint from 16 kHz float32 audio.

        Returns (embedding_or_none, voiced_seconds).
        """
        if strip_silence:
            voiced, voiced_s = self.vad.extract_voiced_audio(audio, threshold=0.42)
        else:
            voiced = np.asarray(audio, dtype=np.float32)
            voiced_s = float(voiced.size) / 16000.0

        if voiced_s < min_voiced_s or voiced.size < 8000:
            return None, voiced_s

        feats = compute_fbank(voiced, 16000)
        if feats.shape[0] < 20:
            return None, voiced_s

        inp = feats[np.newaxis, :, :]  # (1, T, 80)
        with self._lock:
            out = self.session.run(None, {self.input_name: inp})[0]
        emb = l2_normalize(out[0])
        return emb, voiced_s


@dataclass
class SpeakerProfile:
    id: str
    name: str
    color: str
    is_self: bool
    centroid: np.ndarray
    exemplars: List[np.ndarray]
    sample_count: int
    created_at: str
    last_seen_at: str

    def to_public_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "color": self.color,
            "is_self": self.is_self,
            "sample_count": self.sample_count,
            "created_at": self.created_at,
            "last_seen_at": self.last_seen_at,
        }

    def score(self, emb: np.ndarray) -> float:
        """Combined centroid + top-3 exemplar cosine similarity for cross-condition robustness."""
        c_sim = float(np.dot(self.centroid, emb))
        if not self.exemplars:
            return c_sim
        sims = sorted((float(np.dot(ex, emb)) for ex in self.exemplars), reverse=True)
        top_k = sims[: min(3, len(sims))]
        top_mean = sum(top_k) / len(top_k)
        # Weight centroid slightly higher for stability, top-k helps when speaker switches mics/rooms.
        return 0.55 * c_sim + 0.45 * top_mean


@dataclass
class SpeakerMatch:
    speaker: str
    speaker_profile_id: Optional[str]
    speaker_cluster_id: str
    speaker_color: str
    confidence: float
    is_self: bool


class SpeakerStore:
    """Persistent SQLite database of voiceprint profiles and recent segment embeddings."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._profiles: Dict[str, SpeakerProfile] = {}
        self._init_db()
        self._load_all()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS speakers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    color TEXT NOT NULL,
                    is_self INTEGER NOT NULL DEFAULT 0,
                    centroid BLOB NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS speaker_exemplars (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    speaker_id TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL,
                    voiced_secs REAL NOT NULL DEFAULT 1.5,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS segment_embeddings (
                    segment_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    cluster_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    voiced_secs REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_seg_session ON segment_embeddings(session_id, cluster_id);
                CREATE INDEX IF NOT EXISTS idx_seg_created ON segment_embeddings(created_at);
                """
            )
            # Prune old segment embeddings (>30 days) to keep DB compact.
            conn.execute(
                "DELETE FROM segment_embeddings WHERE created_at < datetime('now', '-30 days')"
            )

    def _load_all(self) -> None:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM speakers ORDER BY is_self DESC, name ASC").fetchall()
            ex_rows = conn.execute(
                "SELECT speaker_id, embedding FROM speaker_exemplars ORDER BY id DESC"
            ).fetchall()
            ex_map: Dict[str, List[np.ndarray]] = {}
            for r in ex_rows:
                arr = np.frombuffer(r["embedding"], dtype=np.float32).copy()
                ex_map.setdefault(r["speaker_id"], []).append(l2_normalize(arr))

            self._profiles.clear()
            for r in rows:
                sid = r["id"]
                centroid = l2_normalize(np.frombuffer(r["centroid"], dtype=np.float32).copy())
                self._profiles[sid] = SpeakerProfile(
                    id=sid,
                    name=r["name"],
                    color=r["color"],
                    is_self=bool(r["is_self"]),
                    centroid=centroid,
                    exemplars=ex_map.get(sid, [centroid])[:MAX_EXEMPLARS],
                    sample_count=int(r["sample_count"]),
                    created_at=r["created_at"],
                    last_seen_at=r["last_seen_at"],
                )
            logger.info("Loaded %d persistent speaker profiles", len(self._profiles))

    def list_profiles(self) -> List[SpeakerProfile]:
        with self._lock:
            return sorted(
                self._profiles.values(),
                key=lambda p: (not p.is_self, p.name.lower()),
            )

    def get_profile(self, speaker_id: str) -> Optional[SpeakerProfile]:
        with self._lock:
            return self._profiles.get(speaker_id)

    def get_self_profile(self) -> Optional[SpeakerProfile]:
        with self._lock:
            for p in self._profiles.values():
                if p.is_self:
                    return p
            return None

    def next_color(self) -> str:
        with self._lock:
            used = {p.color for p in self._profiles.values()}
            for c in SPEAKER_PALETTE:
                if c not in used:
                    return c
            return SPEAKER_PALETTE[len(self._profiles) % len(SPEAKER_PALETTE)]

    def match_known(
        self,
        emb: np.ndarray,
        threshold: float,
    ) -> Tuple[Optional[SpeakerProfile], float]:
        with self._lock:
            best_p: Optional[SpeakerProfile] = None
            best_score = -1.0
            second_score = -1.0
            for p in self._profiles.values():
                s = p.score(emb)
                if s > best_score:
                    second_score = best_score
                    best_score = s
                    best_p = p
                elif s > second_score:
                    second_score = s
            if best_p is None or best_score < threshold:
                return None, max(0.0, best_score)
            # Small margin check when two known speakers are very close.
            if second_score > 0 and (best_score - second_score) < 0.035 and best_score < threshold + 0.08:
                return None, best_score
            return best_p, best_score

    def record_segment_embedding(
        self,
        segment_id: str,
        session_id: str,
        cluster_id: str,
        channel: str,
        emb: np.ndarray,
        voiced_secs: float,
    ) -> None:
        blob = np.asarray(l2_normalize(emb), dtype=np.float32).tobytes()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO segment_embeddings
                (segment_id, session_id, cluster_id, channel, embedding, voiced_secs, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (segment_id, session_id, cluster_id, channel, blob, float(voiced_secs), utc_now_iso()),
            )

    def get_segment_embeddings(
        self,
        session_id: Optional[str] = None,
        segment_ids: Optional[List[str]] = None,
        cluster_id: Optional[str] = None,
    ) -> List[Tuple[np.ndarray, float]]:
        with self._lock, self._connect() as conn:
            rows = []
            if segment_ids:
                placeholders = ",".join("?" for _ in segment_ids)
                rows = conn.execute(
                    f"SELECT embedding, voiced_secs FROM segment_embeddings WHERE segment_id IN ({placeholders})",
                    segment_ids,
                ).fetchall()
            elif session_id and cluster_id:
                rows = conn.execute(
                    "SELECT embedding, voiced_secs FROM segment_embeddings WHERE session_id = ? AND cluster_id = ?",
                    (session_id, cluster_id),
                ).fetchall()
            return [
                (l2_normalize(np.frombuffer(r["embedding"], dtype=np.float32).copy()), float(r["voiced_secs"]))
                for r in rows
            ]

    def touch_last_seen(self, speaker_id: str) -> None:
        now = utc_now_iso()
        with self._lock:
            p = self._profiles.get(speaker_id)
            if p:
                p.last_seen_at = now
            with self._connect() as conn:
                conn.execute("UPDATE speakers SET last_seen_at = ? WHERE id = ?", (now, speaker_id))

    def _recompute_centroid(self, exemplars: List[np.ndarray]) -> np.ndarray:
        if not exemplars:
            return np.zeros(EMBEDDING_DIM, dtype=np.float32)
        mat = np.stack([l2_normalize(e) for e in exemplars], axis=0)
        return l2_normalize(mat.mean(axis=0))

    def _select_diverse_exemplars(
        self,
        existing: List[np.ndarray],
        incoming: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Keep up to MAX_EXEMPLARS diverse embeddings (avoid filling the bank with identical clips)."""
        bank = [l2_normalize(e) for e in existing]
        for cand in incoming:
            c = l2_normalize(cand)
            if not bank:
                bank.append(c)
                continue
            max_sim = max(float(np.dot(b, c)) for b in bank)
            # Only add if somewhat distinct (<0.96) OR bank still small.
            if max_sim < 0.96 or len(bank) < 6:
                bank.append(c)
        if len(bank) > MAX_EXEMPLARS:
            # Keep the most recent exemplars while preserving earliest anchor.
            bank = [bank[0]] + bank[-(MAX_EXEMPLARS - 1) :]
        return bank

    def create_or_update_profile(
        self,
        embeddings: List[np.ndarray],
        target_profile_id: Optional[str] = None,
        name: Optional[str] = None,
        color: Optional[str] = None,
        is_self: Optional[bool] = None,
    ) -> SpeakerProfile:
        now = utc_now_iso()
        clean_embs = [l2_normalize(e) for e in embeddings if e is not None and e.size == EMBEDDING_DIM]

        with self._lock:
            # If target_profile_id not given, check if an existing profile has the same name (case-insensitive).
            existing: Optional[SpeakerProfile] = None
            if target_profile_id and target_profile_id in self._profiles:
                existing = self._profiles[target_profile_id]
            elif name:
                for p in self._profiles.values():
                    if p.name.strip().lower() == name.strip().lower():
                        existing = p
                        break

            with self._connect() as conn:
                if is_self:
                    # Only one profile can be marked as `is_self`.
                    conn.execute("UPDATE speakers SET is_self = 0")
                    for p in self._profiles.values():
                        p.is_self = False

                if existing is not None:
                    new_exemplars = self._select_diverse_exemplars(existing.exemplars, clean_embs)
                    new_centroid = self._recompute_centroid(new_exemplars)
                    new_count = existing.sample_count + len(clean_embs)
                    new_name = (name.strip() if name and name.strip() else existing.name)
                    new_color = color or existing.color
                    new_self = existing.is_self if is_self is None else bool(is_self)
                    if new_self and not color:
                        new_color = SELF_COLOR

                    conn.execute(
                        """
                        UPDATE speakers
                        SET name = ?, color = ?, is_self = ?, centroid = ?, sample_count = ?, last_seen_at = ?
                        WHERE id = ?
                        """,
                        (new_name, new_color, int(new_self), new_centroid.tobytes(), new_count, now, existing.id),
                    )
                    conn.execute("DELETE FROM speaker_exemplars WHERE speaker_id = ?", (existing.id,))
                    for ex in new_exemplars:
                        conn.execute(
                            "INSERT INTO speaker_exemplars (speaker_id, embedding, voiced_secs, created_at) VALUES (?, ?, ?, ?)",
                            (existing.id, ex.tobytes(), 1.5, now),
                        )

                    updated = SpeakerProfile(
                        id=existing.id,
                        name=new_name,
                        color=new_color,
                        is_self=new_self,
                        centroid=new_centroid,
                        exemplars=new_exemplars,
                        sample_count=new_count,
                        created_at=existing.created_at,
                        last_seen_at=now,
                    )
                    self._profiles[updated.id] = updated
                    return updated

                # Create brand-new profile.
                if not clean_embs:
                    raise ValueError("Cannot create a new voiceprint without at least one speech sample")
                pid = str(uuid.uuid4())
                final_self = bool(is_self)
                final_name = (name or ("You" if final_self else "Speaker")).strip()
                final_color = color or (SELF_COLOR if final_self else self.next_color())
                exemplars = self._select_diverse_exemplars([], clean_embs)
                centroid = self._recompute_centroid(exemplars)

                conn.execute(
                    """
                    INSERT INTO speakers (id, name, color, is_self, centroid, sample_count, created_at, last_seen_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, final_name, final_color, int(final_self), centroid.tobytes(), len(clean_embs), now, now),
                )
                for ex in exemplars:
                    conn.execute(
                        "INSERT INTO speaker_exemplars (speaker_id, embedding, voiced_secs, created_at) VALUES (?, ?, ?, ?)",
                        (pid, ex.tobytes(), 1.5, now),
                    )
                created = SpeakerProfile(
                    id=pid,
                    name=final_name,
                    color=final_color,
                    is_self=final_self,
                    centroid=centroid,
                    exemplars=exemplars,
                    sample_count=len(clean_embs),
                    created_at=now,
                    last_seen_at=now,
                )
                self._profiles[pid] = created
                return created

    def update_metadata(
        self,
        speaker_id: str,
        name: Optional[str] = None,
        color: Optional[str] = None,
        is_self: Optional[bool] = None,
    ) -> SpeakerProfile:
        with self._lock:
            p = self._profiles.get(speaker_id)
            if p is None:
                raise KeyError(f"Speaker {speaker_id} not found")
            new_name = name.strip() if name and name.strip() else p.name
            new_color = color or p.color
            new_self = p.is_self if is_self is None else bool(is_self)
            with self._connect() as conn:
                if is_self is True:
                    conn.execute("UPDATE speakers SET is_self = 0")
                    for other in self._profiles.values():
                        other.is_self = False
                conn.execute(
                    "UPDATE speakers SET name = ?, color = ?, is_self = ? WHERE id = ?",
                    (new_name, new_color, int(new_self), speaker_id),
                )
            p.name = new_name
            p.color = new_color
            p.is_self = new_self
            return p

    def merge_profiles(self, source_id: str, target_id: str) -> SpeakerProfile:
        if source_id == target_id:
            raise ValueError("Cannot merge speaker into itself")
        with self._lock:
            src = self._profiles.get(source_id)
            tgt = self._profiles.get(target_id)
            if src is None or tgt is None:
                raise KeyError("Source or target speaker not found")
            merged = self.create_or_update_profile(
                embeddings=src.exemplars,
                target_profile_id=target_id,
                is_self=tgt.is_self or src.is_self,
            )
            self.delete_profile(source_id)
            return merged

    def delete_profile(self, speaker_id: str) -> bool:
        with self._lock:
            if speaker_id not in self._profiles:
                return False
            with self._connect() as conn:
                conn.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))
            del self._profiles[speaker_id]
            return True


@dataclass
class SessionCluster:
    cluster_id: str
    display_name: str
    color: str
    centroid: np.ndarray
    count: int = 1
    profile_id: Optional[str] = None
    is_self: bool = False
    segment_ids: List[str] = field(default_factory=list)


class SessionSpeakerTracker:
    """Online speaker diarization + persistent voiceprint identification for one meeting session."""

    def __init__(
        self,
        session_id: str,
        store: SpeakerStore,
        embedder: SpeakerEmbedder,
        cfg: ServerConfig,
        audio_mode: str = "call",
    ):
        self.session_id = session_id
        self.store = store
        self.embedder = embedder
        self.cfg = cfg
        self.audio_mode = audio_mode  # "call" | "room"
        self._clusters: Dict[str, SessionCluster] = {}
        self._next_anon_num = 1
        self._last_by_channel: Dict[str, Tuple[float, SpeakerMatch]] = {}
        self._lock = threading.RLock()

    def set_audio_mode(self, audio_mode: str) -> None:
        self.audio_mode = audio_mode if audio_mode in ("call", "room") else "call"

    def identify(
        self,
        segment_id: str,
        channel: str,
        audio: np.ndarray,
    ) -> Tuple[SpeakerMatch, Optional[dict]]:
        """Identify speaker for a finalized segment.

        Returns `(SpeakerMatch, optional_retroactive_cluster_update)`.
        """
        now = time.monotonic()

        # In Call mode, the local microphone channel (`mic`) is always the local user!
        # Still extract and save embedding so the user can enroll/refine "Me" from any meeting.
        if self.audio_mode == "call" and channel == "mic":
            emb, voiced_s = self.embedder.extract(audio, strip_silence=True, min_voiced_s=self.cfg.speaker_min_voiced_s)
            self_prof = self.store.get_self_profile()
            cluster_id = "mic_self"
            if emb is not None:
                self.store.record_segment_embedding(
                    segment_id, self.session_id, cluster_id, channel, emb, voiced_s
                )
            if self_prof is not None:
                self.store.touch_last_seen(self_prof.id)
                match = SpeakerMatch(
                    speaker=self_prof.name,
                    speaker_profile_id=self_prof.id,
                    speaker_cluster_id=cluster_id,
                    speaker_color=self_prof.color,
                    confidence=0.98,
                    is_self=True,
                )
            else:
                match = SpeakerMatch(
                    speaker="You",
                    speaker_profile_id=None,
                    speaker_cluster_id=cluster_id,
                    speaker_color=SELF_COLOR,
                    confidence=0.95,
                    is_self=True,
                )
            self._last_by_channel[channel] = (now, match)
            return match, None

        # Multi-speaker identification (remote `sys` channel, OR `mic` in Room mode).
        emb, voiced_s = self.embedder.extract(
            audio,
            strip_silence=True,
            min_voiced_s=self.cfg.speaker_min_voiced_s,
        )

        with self._lock:
            if emb is None:
                # Utterance too short (<0.75s voiced, e.g. "Ja", "Okay"): inherit recent speaker on same channel.
                prev = self._last_by_channel.get(channel)
                if prev and (now - prev[0]) < 8.0:
                    inherited = SpeakerMatch(
                        speaker=prev[1].speaker,
                        speaker_profile_id=prev[1].speaker_profile_id,
                        speaker_cluster_id=prev[1].speaker_cluster_id,
                        speaker_color=prev[1].speaker_color,
                        confidence=max(0.4, prev[1].confidence * 0.8),
                        is_self=prev[1].is_self,
                    )
                    self._last_by_channel[channel] = (now, inherited)
                    return inherited, None
                # Fallback anonymous speaker.
                cid = f"{channel}_anon_0"
                match = SpeakerMatch(
                    speaker="Speaker 1",
                    speaker_profile_id=None,
                    speaker_cluster_id=cid,
                    speaker_color=SPEAKER_PALETTE[0],
                    confidence=0.3,
                    is_self=False,
                )
                self._last_by_channel[channel] = (now, match)
                return match, None

            # 1. Try matching persistent known speakers first!
            known_profile, known_score = self.store.match_known(
                emb, threshold=self.cfg.speaker_known_threshold
            )
            if known_profile is not None:
                cid = f"profile_{known_profile.id}"
                cluster = self._clusters.get(cid)
                if cluster is None:
                    cluster = SessionCluster(
                        cluster_id=cid,
                        display_name=known_profile.name,
                        color=known_profile.color,
                        centroid=emb.copy(),
                        count=1,
                        profile_id=known_profile.id,
                        is_self=known_profile.is_self,
                        segment_ids=[segment_id],
                    )
                    self._clusters[cid] = cluster
                else:
                    cluster.centroid = l2_normalize(
                        (cluster.centroid * cluster.count + emb) / (cluster.count + 1)
                    )
                    cluster.count += 1
                    cluster.segment_ids.append(segment_id)

                self.store.record_segment_embedding(
                    segment_id, self.session_id, cid, channel, emb, voiced_s
                )
                self.store.touch_last_seen(known_profile.id)

                match = SpeakerMatch(
                    speaker=known_profile.name,
                    speaker_profile_id=known_profile.id,
                    speaker_cluster_id=cid,
                    speaker_color=known_profile.color,
                    confidence=round(known_score, 3),
                    is_self=known_profile.is_self,
                )
                self._last_by_channel[channel] = (now, match)
                return match, None

            # 2. Match against existing session clusters.
            best_cluster: Optional[SessionCluster] = None
            best_sim = -1.0
            for cl in self._clusters.values():
                sim = float(np.dot(cl.centroid, emb))
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cl

            # Continuity bonus: if same speaker spoke <4s ago on the same channel, lower flip jitter.
            prev = self._last_by_channel.get(channel)
            if prev and (now - prev[0]) < 4.0:
                prev_cl = self._clusters.get(prev[1].speaker_cluster_id)
                if prev_cl is not None:
                    prev_sim = float(np.dot(prev_cl.centroid, emb))
                    if prev_sim >= self.cfg.speaker_cluster_threshold - 0.05 and prev_sim + 0.04 >= best_sim:
                        best_cluster = prev_cl
                        best_sim = prev_sim

            retro_update: Optional[dict] = None
            if best_cluster is not None and best_sim >= self.cfg.speaker_cluster_threshold:
                best_cluster.centroid = l2_normalize(
                    (best_cluster.centroid * best_cluster.count + emb) / (best_cluster.count + 1)
                )
                best_cluster.count += 1
                best_cluster.segment_ids.append(segment_id)

                # Once an anonymous cluster accumulates >=2 utterances, re-check its cleaner
                # averaged centroid against persistent voiceprints!
                if best_cluster.profile_id is None and best_cluster.count in (2, 3, 5):
                    prof, score = self.store.match_known(
                        best_cluster.centroid, threshold=self.cfg.speaker_known_threshold - 0.02
                    )
                    if prof is not None:
                        best_cluster.profile_id = prof.id
                        best_cluster.display_name = prof.name
                        best_cluster.color = prof.color
                        best_cluster.is_self = prof.is_self
                        self.store.touch_last_seen(prof.id)
                        retro_update = {
                            "type": "speaker_updated",
                            "speaker_cluster_id": best_cluster.cluster_id,
                            "speaker_profile_id": prof.id,
                            "speaker": prof.name,
                            "speaker_color": prof.color,
                            "is_self": prof.is_self,
                            "segment_ids": list(best_cluster.segment_ids),
                        }

                self.store.record_segment_embedding(
                    segment_id, self.session_id, best_cluster.cluster_id, channel, emb, voiced_s
                )
                match = SpeakerMatch(
                    speaker=best_cluster.display_name,
                    speaker_profile_id=best_cluster.profile_id,
                    speaker_cluster_id=best_cluster.cluster_id,
                    speaker_color=best_cluster.color,
                    confidence=round(best_sim, 3),
                    is_self=best_cluster.is_self,
                )
                self._last_by_channel[channel] = (now, match)
                return match, retro_update

            # 3. Create new anonymous cluster for this session.
            num = self._next_anon_num
            self._next_anon_num += 1
            cid = f"cluster_{num}"
            color = SPEAKER_PALETTE[(num - 1) % len(SPEAKER_PALETTE)]
            new_cl = SessionCluster(
                cluster_id=cid,
                display_name=f"Speaker {num}",
                color=color,
                centroid=emb.copy(),
                count=1,
                profile_id=None,
                is_self=False,
                segment_ids=[segment_id],
            )
            self._clusters[cid] = new_cl
            self.store.record_segment_embedding(
                segment_id, self.session_id, cid, channel, emb, voiced_s
            )
            match = SpeakerMatch(
                speaker=new_cl.display_name,
                speaker_profile_id=None,
                speaker_cluster_id=cid,
                speaker_color=color,
                confidence=0.65,
                is_self=False,
            )
            self._last_by_channel[channel] = (now, match)
            return match, None

    def find_speaker_split_time(self, audio: np.ndarray) -> Optional[float]:
        """For long segments (>5.5s), check if two distinct speakers spoke back-to-back without pausing.

        Strips silence before embedding each sliding window AND validates the full left vs right
        halves so a brief pause or intonation shift from a single speaker never causes a false split.
        """
        dur_s = float(audio.size) / 16000.0
        if dur_s < 5.5:
            return None
        win_s = 2.0
        hop_s = 1.0
        win_n = int(win_s * 16000)
        hop_n = int(hop_s * 16000)

        windows: List[Tuple[float, np.ndarray]] = []
        pos = 0
        while pos + win_n <= audio.size:
            chunk = audio[pos : pos + win_n]
            emb, _ = self.embedder.extract(chunk, strip_silence=True, min_voiced_s=1.15)
            if emb is not None:
                center_s = (pos + win_n * 0.5) / 16000.0
                windows.append((center_s, emb))
            pos += hop_n

        if len(windows) < 3:
            return None

        min_sim = 1.0
        split_time: Optional[float] = None
        for i in range(len(windows) - 2):
            sim = float(np.dot(windows[i][1], windows[i + 2][1]))
            if sim < min_sim:
                min_sim = sim
                split_time = windows[i + 1][0]

        if split_time is None or min_sim >= min(self.cfg.speaker_split_threshold, 0.42):
            return None
        if not (2.0 <= split_time <= dur_s - 2.0):
            return None

        # Confirm that the entire left half and right half genuinely come from different voices.
        cut = int(split_time * 16000)
        left_emb, left_v = self.embedder.extract(audio[:cut], strip_silence=True, min_voiced_s=1.2)
        right_emb, right_v = self.embedder.extract(audio[cut:], strip_silence=True, min_voiced_s=1.2)
        if left_emb is None or right_emb is None or left_v < 1.2 or right_v < 1.2:
            return None
        half_sim = float(np.dot(left_emb, right_emb))
        if half_sim < 0.40:
            logger.debug(
                "Confirmed mid-utterance speaker change at %.2fs (win_sim=%.3f, half_sim=%.3f)",
                split_time,
                min_sim,
                half_sim,
            )
            return split_time
        return None

    def apply_profile_assignment(
        self,
        cluster_id: str,
        profile: SpeakerProfile,
    ) -> Optional[dict]:
        """Update an active session's cluster in-memory when the user labels a speaker mid-meeting."""
        with self._lock:
            cl = self._clusters.get(cluster_id)
            if cl is None:
                return None
            cl.profile_id = profile.id
            cl.display_name = profile.name
            cl.color = profile.color
            cl.is_self = profile.is_self
            return {
                "type": "speaker_updated",
                "speaker_cluster_id": cluster_id,
                "speaker_profile_id": profile.id,
                "speaker": profile.name,
                "speaker_color": profile.color,
                "is_self": profile.is_self,
                "segment_ids": list(cl.segment_ids),
            }
