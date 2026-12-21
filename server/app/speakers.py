"""High-accuracy speaker detection, voice fingerprinting (WeSpeaker ResNet293-LM ONNX),
duration-aware exemplar clustering, and self-healing online agglomerative re-clustering.

Runs 100% on CPU (0 MiB VRAM) in parallel with GPU Whisper so it adds ~0 ms latency.
Stores compact 256-dim L2-normalized voiceprints (never raw audio) in SQLite so enrolled
or named speakers are recognized automatically across all future meetings.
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

SHERPA_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"
)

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

SELF_COLOR = "#34d399"
MAX_EXEMPLARS = 24
MAX_CLUSTER_EXEMPLARS = 16
EMBEDDING_DIM = 256


def _profile_matches_attendees(profile_name: str, attendee_names: Optional[List[str]]) -> bool:
    """Case-insensitive full or unambiguous first-token match against EventKit attendees."""
    if not attendee_names or not profile_name:
        return False
    p_clean = profile_name.strip().lower()
    if not p_clean:
        return False
    p_tokens = p_clean.split()
    p_first = p_tokens[0] if p_tokens else ""
    for raw in attendee_names:
        a = str(raw or "").strip().lower()
        if not a:
            continue
        if a == p_clean or p_clean in a or a in p_clean:
            return True
        if len(p_first) >= 3 and p_first in a.split():
            return True
    return False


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
    urls = [
        f"{SHERPA_RELEASE_BASE}/{path.name}",
        f"{SHERPA_RELEASE_BASE}/wespeaker_en_voxceleb_resnet293_LM.onnx",
        f"{SHERPA_RELEASE_BASE}/wespeaker_en_voxceleb_resnet34_LM.onnx",
    ]
    last_err: Exception | None = None
    for url in urls:
        try:
            logger.info("Downloading WeSpeaker model from %s", url)
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 10_000_000:
                tmp.replace(path)
                return path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading %s: %s", url, exc)
    raise RuntimeError(f"Could not download WeSpeaker model: {last_err}")


def compute_fbank(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compute Kaldi 80-dim log-mel filterbanks matching sherpa-onnx / WeSpeaker convention."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.samp_freq = float(sample_rate)
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.window_type = "hamming"
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0

    # WeSpeaker/Kaldi fbank expects int16-scale PCM amplitudes with utterance-level CMN.
    scaled = np.asarray(audio, dtype=np.float32) * 32768.0
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(float(sample_rate), scaled.tolist())
    fbank.input_finished()

    num_frames = fbank.num_frames_ready
    if num_frames < 10:
        return np.zeros((0, 80), dtype=np.float32)
    feats = np.stack([fbank.get_frame(i) for i in range(num_frames)], axis=0).astype(np.float32)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


class SpeakerEmbedder:
    """Thread-safe ONNX WeSpeaker ResNet293-LM voiceprint extractor (0 MiB VRAM)."""

    def __init__(self, model_path: Path, vad: SileroVadModel, intra_threads: int = 3):
        ensure_wespeaker_model(model_path)
        self.model_name = model_path.name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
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
        logger.info(
            "Loaded WeSpeaker ONNX (%s) from %s (input=%s, threads=%d)",
            self.model_name,
            model_path,
            self.input_name,
            max(1, int(intra_threads)),
        )

    def extract(
        self,
        audio: np.ndarray,
        strip_silence: bool = True,
        min_voiced_s: float = 0.70,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Extract L2-normalized 256-dim voiceprint from 16 kHz float32 audio.

        Uses strict VAD purity (0.68) first so background music, game SFX, breaths,
        and pauses don't distort the voiceprint; falls back to 0.48 only for soft speech.
        """
        if strip_silence:
            voiced, voiced_s = self.vad.extract_voiced_audio(audio, threshold=0.68)
            if voiced_s < max(min_voiced_s, 0.90):
                voiced_fb, voiced_fb_s = self.vad.extract_voiced_audio(audio, threshold=0.48)
                if voiced_fb_s > voiced_s:
                    voiced, voiced_s = voiced_fb, voiced_fb_s
        else:
            voiced = np.asarray(audio, dtype=np.float32)
            voiced_s = float(voiced.size) / 16000.0

        if voiced_s < min_voiced_s or voiced.size < 8000:
            return None, voiced_s

        feats = compute_fbank(voiced, 16000)
        if feats.shape[0] < 20:
            return None, voiced_s

        inp = feats[np.newaxis, :, :]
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
        c_sim = float(np.dot(self.centroid, emb))
        if not self.exemplars:
            return c_sim
        sims = sorted((float(np.dot(ex, emb)) for ex in self.exemplars), reverse=True)
        top_k = sims[: min(3, len(sims))]
        top_mean = sum(top_k) / len(top_k)
        return 0.50 * c_sim + 0.50 * top_mean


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

    def __init__(self, db_path: Path, model_name: str = ""):
        self.db_path = db_path
        self.model_name = model_name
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
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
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
            # Track active embedding model; if switching models with 0 enrolled speakers,
            # clear old segment_embeddings so incompatible vector spaces never mix.
            if self.model_name:
                row = conn.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()
                prev_model = row["value"] if row else None
                if prev_model != self.model_name:
                    spk_count = conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0]
                    if spk_count == 0:
                        conn.execute("DELETE FROM segment_embeddings")
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_model', ?)",
                        (self.model_name,),
                    )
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

    def match_known_ex(
        self,
        emb: np.ndarray,
        threshold: float,
        attendee_names: Optional[List[str]] = None,
        soft_prior_boost: float = 0.05,
        soft_prior_floor: float = 0.46,
    ) -> Tuple[Optional[SpeakerProfile], float, bool]:
        """Match embedding against persistent profiles with optional EventKit soft-prior boost.

        Attendees NEVER act as a hard filter (uninvited guests must never hijack a colleague's voice).
        Boost applies only when raw cosine >= `soft_prior_floor` (0.46), and returns
        `used_soft_prior=True` so callers avoid auto-enrolling unconfirmed soft-boosted matches.
        """
        with self._lock:
            best_p: Optional[SpeakerProfile] = None
            best_raw = -1.0
            best_eff = -1.0
            second_eff = -1.0
            best_boosted = False
            for p in self._profiles.values():
                raw = p.score(emb)
                eligible_prior = (
                    raw >= soft_prior_floor
                    and _profile_matches_attendees(p.name, attendee_names)
                )
                eff = raw + (soft_prior_boost if eligible_prior else 0.0)
                if eff > best_eff:
                    second_eff = best_eff
                    best_eff = eff
                    best_raw = raw
                    best_p = p
                    best_boosted = eligible_prior and raw < threshold
                elif eff > second_eff:
                    second_eff = eff
            if best_p is None or best_eff < threshold:
                return None, max(0.0, best_raw), False
            if second_eff > 0 and (best_eff - second_eff) < 0.05 and best_eff < threshold + 0.10:
                return None, best_raw, False
            return best_p, best_raw, best_boosted

    def match_known(
        self,
        emb: np.ndarray,
        threshold: float,
        attendee_names: Optional[List[str]] = None,
    ) -> Tuple[Optional[SpeakerProfile], float]:
        prof, raw_score, _boosted = self.match_known_ex(
            emb, threshold=threshold, attendee_names=attendee_names
        )
        return prof, raw_score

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

    def reassign_cluster_embeddings(self, session_id: str, old_cluster_id: str, new_cluster_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE segment_embeddings SET cluster_id = ? WHERE session_id = ? AND cluster_id = ?",
                (new_cluster_id, session_id, old_cluster_id),
            )

    def reassign_segment_ids_cluster(
        self, session_id: str, segment_ids: List[str], new_cluster_id: str
    ) -> None:
        if not segment_ids:
            return
        placeholders = ",".join("?" for _ in segment_ids)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE segment_embeddings SET cluster_id = ? WHERE session_id = ? AND segment_id IN ({placeholders})",
                [new_cluster_id, session_id, *segment_ids],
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

    def get_session_embeddings_ordered(
        self,
        session_id: str,
    ) -> List[Tuple[str, str, str, np.ndarray, float, str]]:
        """Return (segment_id, cluster_id, channel, emb, voiced_secs, created_at) ordered by created_at ASC."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT segment_id, cluster_id, channel, embedding, voiced_secs, created_at
                FROM segment_embeddings
                WHERE session_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
            return [
                (
                    str(r["segment_id"]),
                    str(r["cluster_id"]),
                    str(r["channel"]),
                    l2_normalize(np.frombuffer(r["embedding"], dtype=np.float32).copy()),
                    float(r["voiced_secs"]),
                    str(r["created_at"]),
                )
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
        limit: int = MAX_EXEMPLARS,
    ) -> List[np.ndarray]:
        bank = [l2_normalize(e) for e in existing]
        for cand in incoming:
            c = l2_normalize(cand)
            if not bank:
                bank.append(c)
                continue
            max_sim = max(float(np.dot(b, c)) for b in bank)
            if max_sim < 0.96 or len(bank) < 6:
                bank.append(c)
        if len(bank) > limit:
            bank = [bank[0]] + bank[-(limit - 1) :]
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
                    conn.execute("UPDATE speakers SET is_self = 0")
                    for p in self._profiles.values():
                        p.is_self = False

                if existing is not None:
                    new_exemplars = self._select_diverse_exemplars(existing.exemplars, clean_embs)
                    new_centroid = self._recompute_centroid(new_exemplars)
                    new_count = existing.sample_count + len(clean_embs)
                    new_name = name.strip() if name and name.strip() else existing.name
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
    total_weight: float = 1.0
    count: int = 1
    profile_id: Optional[str] = None
    is_self: bool = False
    exemplars: List[np.ndarray] = field(default_factory=list)
    segment_ids: List[str] = field(default_factory=list)

    def score(self, emb: np.ndarray, anchor_centroid: Optional[np.ndarray] = None) -> float:
        """Combined centroid + top-2 exemplar similarity, guarded against Chimera-cluster poisoning.

        Never allows a single rogue exemplar to pull a low-centroid-similarity (<0.36) speaker
        into an existing cluster, and keeps named persistent-profile clusters anchored to their
        enrolled profile centroid so a different speaker can never hijack a known person's cluster.
        """
        c_sim = float(np.dot(self.centroid, emb))
        p_sim = float(np.dot(anchor_centroid, emb)) if anchor_centroid is not None else None

        if not self.exemplars:
            base = c_sim
        elif c_sim < 0.36:
            # Core centroid disagrees: disallow rogue exemplar boost from hijacking this cluster.
            sims = sorted((float(np.dot(ex, emb)) for ex in self.exemplars), reverse=True)
            top_mean = sum(sims[: min(2, len(sims))]) / min(2, len(sims))
            base = min(0.55 * c_sim + 0.45 * top_mean, c_sim + 0.04)
        else:
            sims = sorted((float(np.dot(ex, emb)) for ex in self.exemplars), reverse=True)
            top_k = sims[: min(2, len(sims))]
            top_mean = sum(top_k) / len(top_k)
            base = 0.55 * c_sim + 0.45 * top_mean

        if p_sim is not None:
            if p_sim < 0.38:
                return min(base, p_sim)
            return min(base, p_sim + 0.06)
        return base

    def add_observation(
        self,
        segment_id: str,
        emb: np.ndarray,
        voiced_secs: float,
        anchor_centroid: Optional[np.ndarray] = None,
    ) -> None:
        self.segment_ids.append(segment_id)
        self.count += 1
        # Only let clean, core-consistent (>= 1.5s voiced, >= 0.52 centroid sim) utterances
        # shift the centroid / exemplar bank so a borderline mixed-speaker handoff can NEVER
        # poison the cluster into absorbing another person!
        c_sim = float(np.dot(self.centroid, emb))
        p_ok = anchor_centroid is None or float(np.dot(anchor_centroid, emb)) >= 0.48
        is_core = (self.count <= 2) or (c_sim >= 0.52 and p_ok)
        if is_core and (voiced_secs >= 1.5 or self.total_weight < 1.5):
            w = min(max(voiced_secs, 0.8), 6.0)
            self.centroid = l2_normalize(
                (self.centroid * self.total_weight + emb * w) / (self.total_weight + w)
            )
            self.total_weight += w
            if voiced_secs >= 1.5 or len(self.exemplars) < 2:
                if not self.exemplars or max(float(np.dot(ex, emb)) for ex in self.exemplars) < 0.94:
                    self.exemplars.append(emb.copy())
                    if len(self.exemplars) > MAX_CLUSTER_EXEMPLARS:
                        # Permanently retain the first 3 founding anchor exemplars so the
                        # original voice can never be FIFO-evicted from its own cluster.
                        keep_anchors = min(3, MAX_CLUSTER_EXEMPLARS - 2)
                        self.exemplars = (
                            self.exemplars[:keep_anchors]
                            + self.exemplars[-(MAX_CLUSTER_EXEMPLARS - keep_anchors) :]
                        )

    def absorb(self, other: "SessionCluster") -> None:
        """Merge `other` cluster into `self`."""
        total = self.total_weight + other.total_weight
        self.centroid = l2_normalize(
            (self.centroid * self.total_weight + other.centroid * other.total_weight) / max(total, 1e-6)
        )
        self.total_weight = total
        self.count += other.count
        for ex in other.exemplars:
            if not self.exemplars or max(float(np.dot(e, ex)) for e in self.exemplars) < 0.94:
                self.exemplars.append(ex.copy())
        if len(self.exemplars) > MAX_CLUSTER_EXEMPLARS:
            self.exemplars = [self.exemplars[0]] + self.exemplars[-(MAX_CLUSTER_EXEMPLARS - 1) :]
        for sid in other.segment_ids:
            if sid not in self.segment_ids:
                self.segment_ids.append(sid)


class SessionSpeakerTracker:
    """Duration-aware multi-exemplar online diarization + self-healing AHC re-clustering."""

    def __init__(
        self,
        session_id: str,
        store: SpeakerStore,
        embedder: SpeakerEmbedder,
        cfg: ServerConfig,
        audio_mode: str = "call",
        persist: bool = True,
        attendee_names: Optional[List[str]] = None,
    ):
        self.session_id = session_id
        self.store = store
        self.embedder = embedder
        self.cfg = cfg
        self.audio_mode = audio_mode if audio_mode in ("call", "room") else "call"
        self.persist = persist
        self.attendee_names: List[str] = [str(n).strip() for n in (attendee_names or []) if str(n).strip()]
        self._clusters: Dict[str, SessionCluster] = {}
        self._next_anon_num = 1
        self._last_by_channel: Dict[str, Tuple[float, SpeakerMatch]] = {}
        self._mic_has_other_speakers: bool = False
        self._lock = threading.RLock()

    def set_attendee_names(self, attendee_names: Optional[List[str]]) -> None:
        with self._lock:
            self.attendee_names = [str(n).strip() for n in (attendee_names or []) if str(n).strip()]

    @property
    def mic_has_other_speakers(self) -> bool:
        return self._mic_has_other_speakers

    def set_audio_mode(self, audio_mode: str) -> None:
        self.audio_mode = audio_mode if audio_mode in ("call", "room") else "call"

    def _is_mic_other_speaker(
        self,
        emb: np.ndarray,
        voiced_s: float,
        now: float,
        self_prof: Optional[SpeakerProfile],
    ) -> bool:
        """Detect when someone other than the local user is speaking into the microphone
        (e.g., an in-person colleague sitting nearby or audio from a second laptop/device
        while the app is still in 'call' mode).

        Uses WeSpeaker ResNet293-LM embeddings already computed for `mic` so genuine local
        speech stays locked to 'You' (typical cosine 0.60-0.90) while another voice
        (typical cosine -0.05..0.25 vs self, or 0.50-0.85 vs a known colleague) routes
        seamlessly into multi-speaker recognition & clustering.
        """
        cl_self = self._clusters.get("mic_self")
        prof_sim = self_prof.score(emb) if self_prof is not None else -1.0
        cl_sim = cl_self.score(emb) if cl_self is not None else -1.0
        self_score = max(prof_sim, cl_sim)
        has_self_anchor = (self_prof is not None) or (
            cl_self is not None and (cl_self.count >= 2 or cl_self.total_weight >= 3.0)
        )

        prev_mic = self._last_by_channel.get("mic")
        prev_mic_cid = (
            prev_mic[1].speaker_cluster_id
            if (prev_mic and (now - prev_mic[0]) < 7.0 and not prev_mic[1].is_self)
            else None
        )

        # 1. Strong match to a known non-self enrolled colleague speaking in the room.
        if voiced_s >= 1.0:
            best_known = -1.0
            for p in self.store.list_profiles():
                if p.is_self:
                    continue
                s = p.score(emb)
                if s > best_known:
                    best_known = s
            if best_known >= 0.45 and (not has_self_anchor or best_known > self_score + 0.12):
                return True

        # 2. Strong match to an existing non-self session cluster (already heard on sys or mic).
        if voiced_s >= 0.9:
            best_other = -1.0
            best_is_prev = False
            for cl in self._clusters.values():
                if cl.is_self or cl.cluster_id == "mic_self":
                    continue
                s = cl.score(emb)
                is_prev = cl.cluster_id == prev_mic_cid
                eff = s + (0.04 if is_prev else 0.0)
                if eff > best_other:
                    best_other = eff
                    best_is_prev = is_prev
            other_thresh = 0.30 if (voiced_s < 1.8 and best_is_prev) else 0.40
            if best_other >= other_thresh and (not has_self_anchor or best_other > self_score + 0.10):
                return True

        # 3. Clearly alien voice vs solid local self anchor -> brand-new colleague in the room!
        if has_self_anchor and voiced_s >= 1.4 and self_score < 0.28:
            return True

        # 4. Short continuation while a colleague is actively holding the mic floor.
        if has_self_anchor and prev_mic_cid is not None and voiced_s < 1.4 and self_score < 0.34:
            return True

        return False

    def identify(
        self,
        segment_id: str,
        channel: str,
        audio: np.ndarray,
        precomputed: Optional[Tuple[Optional[np.ndarray], float]] = None,
        now_ts: Optional[float] = None,
    ) -> Tuple[SpeakerMatch, List[dict]]:
        """Identify speaker for a finalized segment.

        Returns `(SpeakerMatch, list_of_retroactive_speaker_updates)`.
        Accepts optional `precomputed=(emb, voiced_s)` extracted concurrently with Whisper!
        """
        now = time.monotonic() if now_ts is None else float(now_ts)

        if precomputed is not None:
            emb, voiced_s = precomputed
        else:
            emb, voiced_s = self.embedder.extract(
                audio,
                strip_silence=True,
                min_voiced_s=self.cfg.speaker_min_voiced_s,
            )

        # Online Call mode: local microphone (`mic`) defaults to the local user, BUT verifies
        # WeSpeaker embeddings so an in-room colleague or second-device speaker is accurately
        # attributed instead of being mislabeled as "You"!
        if self.audio_mode == "call" and channel == "mic":
            with self._lock:
                self_prof = self.store.get_self_profile()
                cluster_id = "mic_self"

                if emb is None:
                    # Short/unvoiced mic clip (<0.75s): if a colleague was just speaking on mic,
                    # continue attributing to them instead of flipping back to "You" mid-turn.
                    prev_mic = self._last_by_channel.get("mic")
                    if prev_mic and (now - prev_mic[0]) < 7.0 and not prev_mic[1].is_self:
                        inherited = SpeakerMatch(
                            speaker=prev_mic[1].speaker,
                            speaker_profile_id=prev_mic[1].speaker_profile_id,
                            speaker_cluster_id=prev_mic[1].speaker_cluster_id,
                            speaker_color=prev_mic[1].speaker_color,
                            confidence=max(0.45, prev_mic[1].confidence * 0.85),
                            is_self=False,
                        )
                        cl_prev = self._clusters.get(inherited.speaker_cluster_id)
                        if cl_prev is not None:
                            cl_prev.segment_ids.append(segment_id)
                        self._last_by_channel[channel] = (now, inherited)
                        return inherited, []
                    if self_prof is not None:
                        match = SpeakerMatch(
                            speaker=self_prof.name,
                            speaker_profile_id=self_prof.id,
                            speaker_cluster_id=cluster_id,
                            speaker_color=self_prof.color,
                            confidence=0.92,
                            is_self=True,
                        )
                    else:
                        match = SpeakerMatch(
                            speaker="You",
                            speaker_profile_id=None,
                            speaker_cluster_id=cluster_id,
                            speaker_color=SELF_COLOR,
                            confidence=0.90,
                            is_self=True,
                        )
                    cl_self = self._clusters.get(cluster_id)
                    if cl_self is not None:
                        cl_self.segment_ids.append(segment_id)
                    self._last_by_channel[channel] = (now, match)
                    return match, []

                if not self._is_mic_other_speaker(emb, voiced_s, now, self_prof):
                    cl_self = self._clusters.get(cluster_id)
                    if cl_self is None:
                        w = min(max(voiced_s, 0.8), 6.0)
                        cl_self = SessionCluster(
                            cluster_id=cluster_id,
                            display_name=self_prof.name if self_prof else "You",
                            color=self_prof.color if self_prof else SELF_COLOR,
                            centroid=emb.copy(),
                            total_weight=w,
                            count=1,
                            profile_id=self_prof.id if self_prof else None,
                            is_self=True,
                            exemplars=[emb.copy()],
                            segment_ids=[segment_id],
                        )
                        self._clusters[cluster_id] = cl_self
                    else:
                        # Only update the self voiceprint anchor when clean & consistent
                        # so occasional noisy/overlapping clips can never drift the anchor.
                        sim_anchor = cl_self.score(emb)
                        if cl_self.count < 2 or sim_anchor >= 0.38:
                            cl_self.add_observation(segment_id, emb, voiced_s)
                        else:
                            cl_self.segment_ids.append(segment_id)
                            cl_self.count += 1

                    if self.persist:
                        self.store.record_segment_embedding(
                            segment_id, self.session_id, cluster_id, channel, emb, voiced_s
                        )
                    if self_prof is not None:
                        if self.persist:
                            self.store.touch_last_seen(self_prof.id)
                        match = SpeakerMatch(
                            speaker=self_prof.name,
                            speaker_profile_id=self_prof.id,
                            speaker_cluster_id=cluster_id,
                            speaker_color=self_prof.color,
                            confidence=round(max(0.85, self_prof.score(emb)), 3),
                            is_self=True,
                        )
                    else:
                        match = SpeakerMatch(
                            speaker=cl_self.display_name,
                            speaker_profile_id=cl_self.profile_id,
                            speaker_cluster_id=cluster_id,
                            speaker_color=cl_self.color,
                            confidence=0.95,
                            is_self=True,
                        )
                    self._last_by_channel[channel] = (now, match)
                    return match, []

                # Voice on mic clearly belongs to another speaker -> fall through to diarization!
                self._mic_has_other_speakers = True

        with self._lock:
            # Too little voiced speech (<0.75s): inherit recent speaker on same channel.
            if emb is None:
                prev = self._last_by_channel.get(channel)
                if prev and (now - prev[0]) < 10.0:
                    inherited = SpeakerMatch(
                        speaker=prev[1].speaker,
                        speaker_profile_id=prev[1].speaker_profile_id,
                        speaker_cluster_id=prev[1].speaker_cluster_id,
                        speaker_color=prev[1].speaker_color,
                        confidence=max(0.45, prev[1].confidence * 0.85),
                        is_self=prev[1].is_self,
                    )
                    cl = self._clusters.get(inherited.speaker_cluster_id)
                    if cl is not None:
                        cl.segment_ids.append(segment_id)
                    self._last_by_channel[channel] = (now, inherited)
                    return inherited, []
                cid = f"{channel}_anon_0"
                match = SpeakerMatch(
                    speaker="Speaker 1",
                    speaker_profile_id=None,
                    speaker_cluster_id=cid,
                    speaker_color=SPEAKER_PALETTE[0],
                    confidence=0.35,
                    is_self=False,
                )
                self._last_by_channel[channel] = (now, match)
                return match, []

            retro_updates: List[dict] = []

            # 1. Try matching persistent known voiceprints (require >=1.1s voiced so short clips don't false-match).
            if voiced_s >= 1.1:
                known_profile, known_score, used_soft_prior = self.store.match_known_ex(
                    emb,
                    threshold=self.cfg.speaker_known_threshold,
                    attendee_names=self.attendee_names,
                )
                # In hybrid call-mode mic fallback, never re-match self_prof after rejecting self,
                # and relax slightly (0.46) for remembered colleagues heard via room mic.
                if (
                    known_profile is not None
                    and known_profile.is_self
                    and self.audio_mode == "call"
                    and channel == "mic"
                ):
                    known_profile = None
                    known_score = 0.0
                    used_soft_prior = False
                if (
                    known_profile is None
                    and self.audio_mode == "call"
                    and channel == "mic"
                ):
                    for p in self.store.list_profiles():
                        if p.is_self:
                            continue
                        sc = p.score(emb)
                        if sc >= 0.46 and (known_profile is None or sc > known_score):
                            known_profile = p
                            known_score = sc
                            used_soft_prior = False
                if known_profile is not None:
                    cid = f"profile_{known_profile.id}"
                    cluster = self._clusters.get(cid)
                    if cluster is None:
                        w = min(max(voiced_s, 1.0), 6.0)
                        cluster = SessionCluster(
                            cluster_id=cid,
                            display_name=known_profile.name,
                            color=known_profile.color,
                            centroid=emb.copy(),
                            total_weight=w,
                            count=1,
                            profile_id=known_profile.id,
                            is_self=known_profile.is_self,
                            exemplars=[emb.copy()],
                            segment_ids=[segment_id],
                        )
                        self._clusters[cid] = cluster
                    elif used_soft_prior:
                        # Soft-prior match: attach segment ID without drifting centroid/exemplars.
                        cluster.segment_ids.append(segment_id)
                        cluster.count += 1
                    else:
                        cluster.add_observation(
                            segment_id, emb, voiced_s, anchor_centroid=known_profile.centroid
                        )

                    if self.persist:
                        self.store.record_segment_embedding(
                            segment_id, self.session_id, cid, channel, emb, voiced_s
                        )
                        self.store.touch_last_seen(known_profile.id)
                    retro_updates.extend(self._consolidate_clusters())

                    match = SpeakerMatch(
                        speaker=known_profile.name,
                        speaker_profile_id=known_profile.id,
                        speaker_cluster_id=cid,
                        speaker_color=known_profile.color,
                        confidence=round(known_score, 3),
                        is_self=known_profile.is_self,
                    )
                    self._last_by_channel[channel] = (now, match)
                    return match, retro_updates

            # 2. Score against existing session clusters (centroid + top-2 exemplars + turn continuity).
            prev = self._last_by_channel.get(channel)
            prev_cid = prev[1].speaker_cluster_id if (prev and (now - prev[0]) < 6.5) else None

            best_cluster: Optional[SessionCluster] = None
            best_raw_sim = -1.0
            best_eff_sim = -1.0

            for cl in self._clusters.values():
                # Never assign remote `sys` audio or rejected non-self `mic` audio into `mic_self`.
                if self.audio_mode == "call" and (cl.is_self or cl.cluster_id == "mic_self"):
                    continue
                prof_anchor = self.store.get_profile(cl.profile_id) if cl.profile_id else None
                raw_sim = cl.score(emb, anchor_centroid=prof_anchor.centroid if prof_anchor else None)
                eff_sim = raw_sim + (0.045 if cl.cluster_id == prev_cid else 0.0)
                if eff_sim > best_eff_sim:
                    best_eff_sim = eff_sim
                    best_raw_sim = raw_sim
                    best_cluster = cl

            is_short = voiced_s < 1.8
            # Duration-aware match threshold:
            # - Medium/long utterances (>=1.8s): 0.42 (well above <0.20 different-speaker band)
            # - Short utterances (<1.8s): 0.28 (short clips have higher variance, never spawn bogus speakers!)
            match_threshold = self.cfg.speaker_short_threshold if is_short else self.cfg.speaker_cluster_threshold

            if best_cluster is not None and best_eff_sim >= match_threshold:
                best_prof = self.store.get_profile(best_cluster.profile_id) if best_cluster.profile_id else None
                best_cluster.add_observation(
                    segment_id,
                    emb,
                    voiced_s,
                    anchor_centroid=best_prof.centroid if best_prof else None,
                )
                if self.persist:
                    self.store.record_segment_embedding(
                        segment_id, self.session_id, best_cluster.cluster_id, channel, emb, voiced_s
                    )

                # Re-check maturing anonymous clusters against persistent known voiceprints.
                if best_cluster.profile_id is None and best_cluster.total_weight >= 4.0 and best_cluster.count in (2, 3, 5, 8):
                    prof, pscore = self.store.match_known(
                        best_cluster.centroid, threshold=max(0.46, self.cfg.speaker_known_threshold - 0.04)
                    )
                    if prof is not None:
                        best_cluster.profile_id = prof.id
                        best_cluster.display_name = prof.name
                        best_cluster.color = prof.color
                        best_cluster.is_self = prof.is_self
                        if self.persist:
                            self.store.touch_last_seen(prof.id)
                        retro_updates.append(
                            {
                                "type": "speaker_updated",
                                "speaker_cluster_id": best_cluster.cluster_id,
                                "speaker_profile_id": prof.id,
                                "speaker": prof.name,
                                "speaker_color": prof.color,
                                "is_self": prof.is_self,
                                "segment_ids": list(best_cluster.segment_ids),
                            }
                        )

                # Run self-healing online agglomerative consolidation!
                if voiced_s >= 1.5:
                    retro_updates.extend(self._consolidate_clusters())
                    # In case `best_cluster` was absorbed into an older cluster during consolidation,
                    # look up the surviving cluster holding `segment_id`.
                    best_cluster = self._find_cluster_for_segment(segment_id) or best_cluster

                match = SpeakerMatch(
                    speaker=best_cluster.display_name,
                    speaker_profile_id=best_cluster.profile_id,
                    speaker_cluster_id=best_cluster.cluster_id,
                    speaker_color=best_cluster.color,
                    confidence=round(max(0.0, best_raw_sim), 3),
                    is_self=best_cluster.is_self,
                )
                self._last_by_channel[channel] = (now, match)
                return match, retro_updates

            # Short clip that didn't hit 0.28, but still isn't clearly alien (<0.22): inherit prev speaker.
            if is_short and prev_cid and best_raw_sim >= 0.22:
                prev_cl = self._clusters.get(prev_cid)
                if prev_cl is not None:
                    prev_cl.segment_ids.append(segment_id)
                    if self.persist:
                        self.store.record_segment_embedding(
                            segment_id, self.session_id, prev_cl.cluster_id, channel, emb, voiced_s
                        )
                    match = SpeakerMatch(
                        speaker=prev_cl.display_name,
                        speaker_profile_id=prev_cl.profile_id,
                        speaker_cluster_id=prev_cl.cluster_id,
                        speaker_color=prev_cl.color,
                        confidence=round(max(0.35, best_raw_sim), 3),
                        is_self=prev_cl.is_self,
                    )
                    self._last_by_channel[channel] = (now, match)
                    return match, []

            # 3. Genuinely distinct new speaker -> create new session cluster.
            num = self._next_anon_num
            self._next_anon_num += 1
            cid = f"cluster_{num}"
            color = SPEAKER_PALETTE[(num - 1) % len(SPEAKER_PALETTE)]
            w = min(max(voiced_s, 0.8), 6.0)
            new_cl = SessionCluster(
                cluster_id=cid,
                display_name=f"Speaker {num}",
                color=color,
                centroid=emb.copy(),
                total_weight=w,
                count=1,
                profile_id=None,
                is_self=False,
                exemplars=[emb.copy()],
                segment_ids=[segment_id],
            )
            self._clusters[cid] = new_cl
            if self.persist:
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
            return match, []

    def _find_cluster_for_segment(self, segment_id: str) -> Optional[SessionCluster]:
        for cl in self._clusters.values():
            if segment_id in cl.segment_ids:
                return cl
        return None

    def _cluster_pair_similarity(self, a: SessionCluster, b: SessionCluster) -> Tuple[float, float]:
        """Return (centroid_sim, max_bridge_exemplar_sim) between two clusters."""
        c_sim = float(np.dot(a.centroid, b.centroid))
        bridge = c_sim
        if a.exemplars and b.exemplars:
            bridge = max(float(np.dot(ea, eb)) for ea in a.exemplars for eb in b.exemplars)
        return c_sim, bridge

    def _consolidate_clusters(self) -> List[dict]:
        """Self-healing online Agglomerative Hierarchical Clustering (AHC).

        Merges over-split anonymous clusters whenever accumulating speech bridges them
        above the calibrated threshold, emitting `speaker_updated` events for instant UI repair.
        """
        updates: List[dict] = []
        merged_any = True
        while merged_any and len(self._clusters) >= 2:
            merged_any = False
            clusters = list(self._clusters.values())
            best_pair: Optional[Tuple[SessionCluster, SessionCluster, float]] = None

            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    a, b = clusters[i], clusters[j]
                    # Never merge two DIFFERENT known named profiles, and never merge `mic_self`
                    # with a non-self cluster (especially in hybrid call+room meetings).
                    if a.profile_id and b.profile_id and a.profile_id != b.profile_id:
                        continue
                    if a.is_self != b.is_self:
                        continue
                    c_sim, bridge = self._cluster_pair_similarity(a, b)
                    # Guard named profile clusters against absorbing another speaker's cluster via
                    # a single noisy bridge exemplar.
                    if a.profile_id and not b.profile_id:
                        pa = self.store.get_profile(a.profile_id)
                        if pa is not None and float(np.dot(pa.centroid, b.centroid)) < max(0.46, self.cfg.speaker_merge_threshold):
                            continue
                    elif b.profile_id and not a.profile_id:
                        pb = self.store.get_profile(b.profile_id)
                        if pb is not None and float(np.dot(pb.centroid, a.centroid)) < max(0.46, self.cfg.speaker_merge_threshold):
                            continue
                    should_merge = (
                        c_sim >= max(0.46, self.cfg.speaker_merge_threshold)
                        or (c_sim >= self.cfg.speaker_merge_threshold - 0.03 and bridge >= 0.58)
                    )
                    if should_merge:
                        score = 0.6 * c_sim + 0.4 * bridge
                        if best_pair is None or score > best_pair[2]:
                            best_pair = (a, b, score)

            if best_pair is not None:
                a, b, score = best_pair
                # Survivor preference: known profile > heavier (more voiced seconds) cluster.
                if b.profile_id and not a.profile_id:
                    survivor, absorbed = b, a
                elif a.profile_id and not b.profile_id:
                    survivor, absorbed = a, b
                elif b.total_weight > a.total_weight:
                    survivor, absorbed = b, a
                else:
                    survivor, absorbed = a, b

                moved_ids = list(absorbed.segment_ids)
                old_cid = absorbed.cluster_id
                survivor.absorb(absorbed)
                del self._clusters[old_cid]
                if self.persist:
                    self.store.reassign_cluster_embeddings(self.session_id, old_cid, survivor.cluster_id)

                # Update _last_by_channel references if they pointed at the absorbed cluster.
                for ch_k, (ts, m) in list(self._last_by_channel.items()):
                    if m.speaker_cluster_id == old_cid:
                        self._last_by_channel[ch_k] = (
                            ts,
                            SpeakerMatch(
                                speaker=survivor.display_name,
                                speaker_profile_id=survivor.profile_id,
                                speaker_cluster_id=survivor.cluster_id,
                                speaker_color=survivor.color,
                                confidence=m.confidence,
                                is_self=survivor.is_self,
                            ),
                        )

                logger.info(
                    "AHC merged %s (%d segs) -> %s (%s) [score=%.3f]",
                    old_cid,
                    len(moved_ids),
                    survivor.cluster_id,
                    survivor.display_name,
                    score,
                )
                updates.append(
                    {
                        "type": "speaker_updated",
                        "speaker_cluster_id": survivor.cluster_id,
                        "speaker_profile_id": survivor.profile_id,
                        "speaker": survivor.display_name,
                        "speaker_color": survivor.color,
                        "is_self": survivor.is_self,
                        "segment_ids": moved_ids,
                    }
                )
                merged_any = True

        return updates

    def analyze_speaker_split(
        self, audio: np.ndarray
    ) -> Tuple[Optional[float], Optional[Tuple[Optional[np.ndarray], float]]]:
        """Fast 2-stage mid-utterance speaker-change check for segments >= 5.5s.

        Stage 1 compares only the left/right halves (2 WeSpeaker calls instead of 5-7!).
        If both halves match (single speaker, >95% of utterances), returns `(None, (merged_emb, voiced_s))`
        immediately so `identify()` reuses the embedding with 0 ms extra compute.
        Only if the two halves diverge (`half_sim < 0.44`) does Stage 2 localize the exact cut point.
        """
        dur_s = float(audio.size) / 16000.0
        if dur_s < 5.5:
            return None, None

        mid = audio.size // 2
        left_emb, left_v = self.embedder.extract(audio[:mid], strip_silence=True, min_voiced_s=1.1)
        right_emb, right_v = self.embedder.extract(audio[mid:], strip_silence=True, min_voiced_s=1.1)

        if left_emb is None or right_emb is None:
            single = left_emb if left_emb is not None else right_emb
            return None, (single, left_v + right_v) if single is not None else None

        mid_sim = float(np.dot(left_emb, right_emb))
        if mid_sim >= 0.44:
            # Same speaker across both halves -> merge embeddings weighted by voiced duration!
            merged = l2_normalize(left_emb * max(left_v, 0.5) + right_emb * max(right_v, 0.5))
            return None, (merged, left_v + right_v)

        # Candidate speaker switch! Localize boundary with 2.0s windows stepped every 1.0s.
        win_n = int(2.0 * 16000)
        hop_n = int(1.0 * 16000)
        windows: List[Tuple[float, np.ndarray]] = []
        pos = 0
        while pos + win_n <= audio.size:
            chunk = audio[pos : pos + win_n]
            emb, _ = self.embedder.extract(chunk, strip_silence=True, min_voiced_s=1.2)
            if emb is not None:
                center_s = (pos + win_n * 0.5) / 16000.0
                windows.append((center_s, emb))
            pos += hop_n

        if len(windows) < 3:
            merged = l2_normalize(left_emb * max(left_v, 0.5) + right_emb * max(right_v, 0.5))
            return None, (merged, left_v + right_v)

        min_sim = 1.0
        split_time: Optional[float] = None
        for i in range(len(windows) - 2):
            sim = float(np.dot(windows[i][1], windows[i + 2][1]))
            if sim < min_sim:
                min_sim = sim
                split_time = windows[i + 1][0]

        if split_time is None or min_sim >= self.cfg.speaker_split_threshold:
            merged = l2_normalize(left_emb * max(left_v, 0.5) + right_emb * max(right_v, 0.5))
            return None, (merged, left_v + right_v)
        if not (2.0 <= split_time <= dur_s - 2.0):
            merged = l2_normalize(left_emb * max(left_v, 0.5) + right_emb * max(right_v, 0.5))
            return None, (merged, left_v + right_v)

        cut = int(split_time * 16000)
        l2_emb, l2_v = self.embedder.extract(audio[:cut], strip_silence=True, min_voiced_s=1.3)
        r2_emb, r2_v = self.embedder.extract(audio[cut:], strip_silence=True, min_voiced_s=1.3)
        if l2_emb is None or r2_emb is None or l2_v < 1.3 or r2_v < 1.3:
            merged = l2_normalize(left_emb * max(left_v, 0.5) + right_emb * max(right_v, 0.5))
            return None, (merged, left_v + right_v)
        half_sim = float(np.dot(l2_emb, r2_emb))
        if half_sim < 0.34:
            logger.debug(
                "Confirmed mid-utterance speaker change at %.2fs (win_sim=%.3f, half_sim=%.3f)",
                split_time,
                min_sim,
                half_sim,
            )
            return split_time, None
        merged = l2_normalize(l2_emb * l2_v + r2_emb * r2_v)
        return None, (merged, l2_v + r2_v)

    def find_speaker_split_time(self, audio: np.ndarray) -> Optional[float]:
        """For long segments (>5.5s), detect if two genuinely different speakers spoke back-to-back."""
        split_t, _ = self.analyze_speaker_split(audio)
        return split_t

    def apply_profile_assignment(
        self,
        cluster_id: str,
        profile: SpeakerProfile,
    ) -> Optional[dict]:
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

    def split_segments_to_profile(
        self,
        segment_ids: List[str],
        profile: SpeakerProfile,
    ) -> Tuple[str, List[dict]]:
        """Split a subset of segments (e.g. 'From here in this turn') out of their old cluster
        into a clean cluster for `profile`, de-contaminating the old cluster's centroid/exemplars
        so future turns from both speakers are accurately separated."""
        seg_set = set(segment_ids)
        if not seg_set:
            return f"profile_{profile.id}", []

        with self._lock:
            new_cid = f"profile_{profile.id}"
            touched_old: List[SessionCluster] = []
            for cl in list(self._clusters.values()):
                if cl.cluster_id == new_cid:
                    continue
                before_n = len(cl.segment_ids)
                cl.segment_ids = [sid for sid in cl.segment_ids if sid not in seg_set]
                if len(cl.segment_ids) < before_n:
                    cl.count = len(cl.segment_ids)
                    touched_old.append(cl)

            # Rebuild every touched old cluster from its remaining clean embeddings / profile anchor
            # so any poisoned exemplars from the split-out speaker are completely purged!
            for old_cl in touched_old:
                if not old_cl.segment_ids:
                    del self._clusters[old_cl.cluster_id]
                    continue
                rem_samples = self.store.get_segment_embeddings(
                    session_id=self.session_id,
                    segment_ids=old_cl.segment_ids,
                )
                old_prof = self.store.get_profile(old_cl.profile_id) if old_cl.profile_id else None
                clean_embs = select_inlier_embeddings(rem_samples, min_cosine=0.45) if rem_samples else []
                if old_prof is not None:
                    old_cl.centroid = old_prof.centroid.copy()
                    old_cl.exemplars = [e.copy() for e in old_prof.exemplars[:MAX_CLUSTER_EXEMPLARS]]
                    old_cl.total_weight = max(4.0, float(len(clean_embs)) * 2.0)
                elif clean_embs:
                    old_cl.centroid = l2_normalize(np.mean(clean_embs, axis=0))
                    old_cl.exemplars = [e.copy() for e in clean_embs[:MAX_CLUSTER_EXEMPLARS]]
                    old_cl.total_weight = max(1.0, float(len(clean_embs)) * 2.0)

            # Create or update target cluster for `profile`.
            target_cl = self._clusters.get(new_cid)
            if target_cl is None:
                target_cl = SessionCluster(
                    cluster_id=new_cid,
                    display_name=profile.name,
                    color=profile.color,
                    centroid=profile.centroid.copy(),
                    total_weight=max(4.0, float(len(seg_set)) * 2.0),
                    count=len(seg_set),
                    profile_id=profile.id,
                    is_self=profile.is_self,
                    exemplars=[e.copy() for e in profile.exemplars[:MAX_CLUSTER_EXEMPLARS]],
                    segment_ids=list(segment_ids),
                )
                self._clusters[new_cid] = target_cl
            else:
                target_cl.profile_id = profile.id
                target_cl.display_name = profile.name
                target_cl.color = profile.color
                target_cl.is_self = profile.is_self
                target_cl.centroid = profile.centroid.copy()
                target_cl.exemplars = [e.copy() for e in profile.exemplars[:MAX_CLUSTER_EXEMPLARS]]
                for sid in segment_ids:
                    if sid not in target_cl.segment_ids:
                        target_cl.segment_ids.append(sid)
                target_cl.count = len(target_cl.segment_ids)

            if self.persist:
                self.store.reassign_segment_ids_cluster(self.session_id, list(seg_set), new_cid)

            # Update _last_by_channel so immediate follow-up speech inherits the newly split speaker!
            for ch_k, (ts, m) in list(self._last_by_channel.items()):
                if any(old_cl.cluster_id == m.speaker_cluster_id for old_cl in touched_old):
                    self._last_by_channel[ch_k] = (
                        ts,
                        SpeakerMatch(
                            speaker=profile.name,
                            speaker_profile_id=profile.id,
                            speaker_cluster_id=new_cid,
                            speaker_color=profile.color,
                            confidence=0.90,
                            is_self=profile.is_self,
                        ),
                    )

            evt = {
                "type": "speaker_updated",
                "speaker_cluster_id": new_cid,
                "speaker_profile_id": profile.id,
                "speaker": profile.name,
                "speaker_color": profile.color,
                "is_self": profile.is_self,
                "segment_ids": list(segment_ids),
            }
            return new_cid, [evt]

    def finalize_replay(self) -> None:
        """Run a final AHC consolidation + persistent profile check after offline session replay."""
        with self._lock:
            self._consolidate_clusters()
            upgraded = False
            thresh = max(0.46, self.cfg.speaker_known_threshold - 0.04)
            for cl in list(self._clusters.values()):
                if cl.profile_id is not None:
                    continue
                if self.audio_mode == "call" and (cl.is_self or cl.cluster_id == "mic_self"):
                    continue
                if cl.total_weight < 2.0:
                    continue
                prof, _ = self.store.match_known(cl.centroid, threshold=thresh)
                if prof is not None:
                    cl.profile_id = prof.id
                    cl.display_name = prof.name
                    cl.color = prof.color
                    cl.is_self = prof.is_self
                    upgraded = True
            if upgraded:
                self._consolidate_clusters()


def _parse_iso_timestamp(iso_str: str, fallback: float) -> float:
    try:
        return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
    except Exception:
        return fallback


def reidentify_session(
    session_id: str,
    store: SpeakerStore,
    embedder: SpeakerEmbedder,
    cfg: ServerConfig,
    audio_mode: str = "call",
) -> Dict[str, dict]:
    """Replay stored segment embeddings for `session_id` against current `SpeakerStore` (CPU-only, read-only).

    Does NOT mutate `segment_embeddings`, so repeated re-identifications are 100% idempotent.
    Returns `{ seg_id: { speaker, speaker_profile_id, speaker_cluster_id, speaker_color, speaker_confidence, is_self } }`.
    """
    rows = store.get_session_embeddings_ordered(session_id)
    if not rows:
        return {}

    mode = audio_mode if audio_mode in ("call", "room") else "call"
    tracker = SessionSpeakerTracker(
        session_id=session_id,
        store=store,
        embedder=embedder,
        cfg=cfg,
        audio_mode=mode,
        persist=False,
    )
    empty_audio = np.zeros(0, dtype=np.float32)
    updates: Dict[str, dict] = {}
    seg_embs: Dict[str, np.ndarray] = {}

    for idx, (seg_id, _orig_cid, channel, emb, voiced_secs, created_at) in enumerate(rows):
        ts = _parse_iso_timestamp(created_at, fallback=float(idx) * 3.0)
        match, retro_updates = tracker.identify(
            seg_id,
            channel,
            empty_audio,
            precomputed=(emb, voiced_secs),
            now_ts=ts,
        )
        seg_embs[seg_id] = emb
        updates[seg_id] = {
            "speaker": match.speaker,
            "speaker_profile_id": match.speaker_profile_id,
            "speaker_cluster_id": match.speaker_cluster_id,
            "speaker_color": match.speaker_color,
            "speaker_confidence": round(float(match.confidence), 3),
            "is_self": bool(match.is_self),
        }
        for upd in retro_updates:
            for sid in upd.get("segment_ids", []):
                if sid in updates:
                    updates[sid]["speaker"] = upd["speaker"]
                    updates[sid]["speaker_profile_id"] = upd["speaker_profile_id"]
                    updates[sid]["speaker_cluster_id"] = upd["speaker_cluster_id"]
                    updates[sid]["speaker_color"] = upd["speaker_color"]
                    updates[sid]["is_self"] = bool(upd["is_self"])

    tracker.finalize_replay()

    for cl in tracker._clusters.values():
        prof = store.get_profile(cl.profile_id) if cl.profile_id else None
        for sid in cl.segment_ids:
            if sid in updates:
                entry = updates[sid]
                entry["speaker"] = cl.display_name
                entry["speaker_profile_id"] = cl.profile_id
                entry["speaker_cluster_id"] = cl.cluster_id
                entry["speaker_color"] = cl.color
                entry["is_self"] = bool(cl.is_self)
                if prof is not None and sid in seg_embs:
                    entry["speaker_confidence"] = round(
                        max(float(entry["speaker_confidence"]), float(prof.score(seg_embs[sid]))),
                        3,
                    )

    return updates


def select_inlier_embeddings(
    candidates: List[Tuple[np.ndarray, float]],
    min_cosine: float = 0.50,
) -> List[np.ndarray]:
    """Median-anchored inlier filtering for session-based voice enrollment.

    Rejects stray other-speaker bleed by locating the dominant medoid neighborhood,
    computing its coordinatewise median centroid, and retaining only embeddings with
    cosine similarity >= `min_cosine` to that dominant centroid.
    """
    clean = [
        (l2_normalize(emb), float(v))
        for emb, v in candidates
        if emb is not None and emb.size == EMBEDDING_DIM
    ]
    if not clean:
        return []
    if len(clean) == 1:
        return [clean[0][0]]
    if len(clean) == 2:
        (e0, v0), (e1, v1) = clean
        if float(np.dot(e0, e1)) >= min_cosine:
            return [e0, e1] if v0 >= v1 else [e1, e0]
        return [e0] if v0 >= v1 else [e1]

    embs = [e for e, _ in clean]
    weights = np.array([max(v, 0.5) for _, v in clean], dtype=np.float32)
    mat = np.stack(embs, axis=0)
    sim_mat = mat @ mat.T

    # Find the medoid sitting inside the strongest voiced-duration-weighted neighborhood.
    best_idx = 0
    best_key = (-1.0, -1.0)
    for i in range(len(embs)):
        nbr_weight = float(weights[sim_mat[i] >= min_cosine].sum())
        pos_support = float((np.maximum(0.0, sim_mat[i]) * weights).sum())
        key = (nbr_weight, pos_support)
        if key > best_key:
            best_key = key
            best_idx = i

    nbr_mask = sim_mat[best_idx] >= min_cosine
    anchor = l2_normalize(np.median(mat[nbr_mask], axis=0))
    sims = mat @ anchor
    inlier_idxs = [i for i in range(len(embs)) if float(sims[i]) >= min_cosine]

    if len(inlier_idxs) >= 2:
        refined = l2_normalize(np.median(mat[inlier_idxs], axis=0))
        sims = mat @ refined
        refined_idxs = [i for i in range(len(embs)) if float(sims[i]) >= min_cosine]
        if refined_idxs:
            inlier_idxs = refined_idxs

    if not inlier_idxs:
        inlier_idxs = [best_idx]

    # Place the cleanest, most prototypical sample first so it anchors exemplar retention.
    inlier_idxs.sort(key=lambda i: (float(sims[i]), float(weights[i])), reverse=True)
    return [embs[i] for i in inlier_idxs]


def _kmeans_pp_cosine(points: np.ndarray, k: int, iters: int = 25) -> np.ndarray:
    """Deterministic farthest-first + k-means clustering on L2-normalized spectral rows."""
    n = points.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)
    k = min(k, n)
    norms = np.clip(np.linalg.norm(points, axis=1, keepdims=True), 1e-9, None)
    x = points / norms
    centers = [x[0].copy()]
    for _ in range(1, k):
        sims = np.max(x @ np.stack(centers, axis=0).T, axis=1)
        dists = 1.0 - sims
        idx = int(np.argmax(dists))
        centers.append(x[idx].copy())
    c_mat = np.stack(centers, axis=0)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        new_labels = np.argmax(x @ c_mat.T, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                mean = x[mask].mean(axis=0)
                nrm = float(np.linalg.norm(mean))
                if nrm > 1e-9:
                    c_mat[j] = mean / nrm
    return labels


def global_spectral_vbx_cluster(
    items: List[Tuple[int, np.ndarray, float, int]],
    store: SpeakerStore,
    cfg: ServerConfig,
    attendee_names: Optional[List[str]] = None,
    max_speakers: int = 18,
) -> Dict[int, dict]:
    """Zero-gate pure-numpy global offline diarization + temporal Viterbi smoothing.

    Handles 1..18+ speakers (no 4-speaker Sortformer cap!), eliminates single-pass online drift,
    smooths brief `<1.6s` backchannels via log-domain HMM Viterbi decoding, and matches final
    cluster centroids against `SpeakerStore` with EventKit soft-prior boost (`>=0.46` floor).

    `items`: list of `(seg_idx, emb, voiced_secs, start_ms)`.
    """
    if not items:
        return {}
    items = sorted(items, key=lambda x: x[3])
    n = len(items)
    embs = np.stack([l2_normalize(it[1]) for it in items], axis=0).astype(np.float32)
    weights = np.array([min(max(float(it[2]), 0.6), 6.0) for it in items], dtype=np.float32)

    if n == 1:
        labels = np.zeros(1, dtype=np.int32)
    else:
        sim = np.clip(embs @ embs.T, -1.0, 1.0)
        # Sparse symmetrized k-NN cosine affinity graph
        k_nn = min(max(3, int(np.sqrt(n))), n - 1)
        aff = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            row = sim[i].copy()
            row[i] = -2.0
            nbrs = np.argpartition(row, -k_nn)[-k_nn:]
            for j in nbrs:
                if row[j] >= 0.24:
                    aff[i, j] = float(row[j] ** 2)
        aff = 0.5 * (aff + aff.T)
        np.fill_diagonal(aff, 1.0)

        deg = np.clip(aff.sum(axis=1), 1e-9, None)
        inv_sqrt_d = 1.0 / np.sqrt(deg)
        lap = np.eye(n, dtype=np.float32) - (inv_sqrt_d[:, None] * aff * inv_sqrt_d[None, :])
        evals, evecs = np.linalg.eigh(lap)

        k_max = min(max_speakers, n)
        # Eigengap over low-eigenvalue cluster modes
        best_k = 1
        best_gap = 0.0
        for k in range(1, min(k_max, len(evals))):
            if evals[k - 1] > 0.42:
                break
            gap = float(evals[k] - evals[k - 1])
            if gap > best_gap and evals[k - 1] <= 0.36:
                best_gap = gap
                best_k = k
        if best_gap < 0.04:
            # Conservative fallback: start with at most min(k_max, 6) if median pairwise sim is low
            med_sim = float(np.median(sim[np.triu_indices(n, k=1)]))
            best_k = 1 if med_sim >= 0.44 else min(k_max, 4)

        spec_feats = evecs[:, :best_k]
        labels = _kmeans_pp_cosine(spec_feats, best_k)

        # Merge over-split clusters whose duration-weighted centroids agree above threshold.
        merge_thresh = max(0.45, cfg.speaker_merge_threshold)
        while True:
            uniq = sorted(set(labels.tolist()))
            if len(uniq) <= 1:
                break
            centroids = {}
            for u in uniq:
                m = labels == u
                centroids[u] = l2_normalize((embs[m] * weights[m, None]).sum(axis=0))
            best_pair = None
            best_csim = merge_thresh
            for a_i in range(len(uniq)):
                for b_i in range(a_i + 1, len(uniq)):
                    ua, ub = uniq[a_i], uniq[b_i]
                    cs = float(np.dot(centroids[ua], centroids[ub]))
                    if cs >= best_csim:
                        best_csim = cs
                        best_pair = (ua, ub)
            if best_pair is None:
                break
            keep, drop = best_pair
            labels[labels == drop] = keep

    # Re-index cluster labels 0..C-1 and compute centroids.
    uniq = sorted(set(labels.tolist()))
    remap = {u: idx for idx, u in enumerate(uniq)}
    labels = np.array([remap[int(u)] for u in labels], dtype=np.int32)
    num_c = len(uniq)
    centroids = np.stack(
        [l2_normalize((embs[labels == c] * weights[labels == c, None]).sum(axis=0)) for c in range(num_c)],
        axis=0,
    )

    # Log-domain HMM Viterbi temporal smoothing (prevents brief backchannel flips!).
    if num_c >= 2 and n >= 3:
        dp = np.full((n, num_c), -1e9, dtype=np.float32)
        bt = np.zeros((n, num_c), dtype=np.int32)
        emit = (embs @ centroids.T) * 6.0
        dp[0] = emit[0]
        for t in range(1, n):
            # Shorter clips get stronger self-transition stickiness.
            stay = 1.65 if items[t][2] < 1.6 else 0.95
            for c in range(num_c):
                scores = dp[t - 1].copy()
                scores[c] += stay
                prev_c = int(np.argmax(scores))
                dp[t, c] = scores[prev_c] + emit[t, c]
                bt[t, c] = prev_c
        path = np.zeros(n, dtype=np.int32)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(n - 2, -1, -1):
            path[t] = bt[t + 1, path[t + 1]]
        labels = path

    # Match surviving clusters against persistent SpeakerStore (with EventKit soft-prior boost).
    cluster_meta: Dict[int, dict] = {}
    anon_num = 1
    match_thresh = max(0.46, cfg.speaker_known_threshold - 0.03)
    for c in range(num_c):
        m = labels == c
        if not np.any(m):
            continue
        cent = l2_normalize((embs[m] * weights[m, None]).sum(axis=0))
        prof, raw_score, _used_prior = store.match_known_ex(
            cent,
            threshold=match_thresh,
            attendee_names=attendee_names,
        )
        if prof is not None:
            cluster_meta[c] = {
                "speaker": prof.name,
                "speaker_profile_id": prof.id,
                "speaker_cluster_id": f"profile_{prof.id}",
                "speaker_color": prof.color,
                "is_self": bool(prof.is_self),
                "centroid": cent,
            }
        else:
            cid = f"cluster_{anon_num}"
            color = SPEAKER_PALETTE[(anon_num - 1) % len(SPEAKER_PALETTE)]
            cluster_meta[c] = {
                "speaker": f"Speaker {anon_num}",
                "speaker_profile_id": None,
                "speaker_cluster_id": cid,
                "speaker_color": color,
                "is_self": False,
                "centroid": cent,
            }
            anon_num += 1

    out: Dict[int, dict] = {}
    for idx, (seg_idx, emb, _vs, _ms) in enumerate(items):
        c = int(labels[idx])
        meta = cluster_meta[c]
        conf = max(0.0, float(np.dot(emb, meta["centroid"])))
        out[seg_idx] = {
            "speaker": meta["speaker"],
            "speaker_profile_id": meta["speaker_profile_id"],
            "speaker_cluster_id": meta["speaker_cluster_id"],
            "speaker_color": meta["speaker_color"],
            "speaker_confidence": round(conf, 3),
            "is_self": meta["is_self"],
        }
    return out
