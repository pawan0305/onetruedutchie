"""FastAPI + WebSocket server for OneTrueDutchie private GPU backend (0-VRAM idle lifecycle)."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import os
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional

import httpx
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from .config import (
    STT_PRESETS,
    ServerConfig,
    SttPreset,
    load_config,
    normalize_allowed_languages,
    resolve_stt_preset_id,
)
from .dictate import DictationService
from .embedder import MultilingualTextEmbedder
from .gpu_manager import ManagedLlamaServer
from .llm_router import LlmBusyError, LlmPriorityRouter
from .pipeline import SessionConfig, StreamingPipeline
from .polish import PolishCancelledError, PolishCoordinator
from .smart_turn import SmartTurnV3
from .speakers import SpeakerEmbedder, SpeakerStore, reidentify_session, select_inlier_embeddings
from .stt import SttEngine
from .translator import LocalTranslator
from .vad import SileroVadModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dutchie.server")


class ServerRuntime:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        # CPU-only ONNX models (~140 MB RAM, 0 MiB GPU VRAM): always ready instantly.
        self.vad = SileroVadModel(cfg.silero_vad_path)
        self.smart_turn = SmartTurnV3(
            cfg.smart_turn_path,
            enabled=cfg.smart_turn_enabled,
            intra_threads=cfg.smart_turn_intra_threads,
        )
        self.embedder = SpeakerEmbedder(
            cfg.wespeaker_path,
            self.vad,
            intra_threads=cfg.speaker_intra_threads,
        )
        self.text_embedder = MultilingualTextEmbedder(
            cfg.embed_dir,
            repo=cfg.embed_model_repo,
            intra_threads=cfg.embed_intra_threads,
            idle_unload_s=cfg.embed_idle_unload_s,
        )
        self.speakers = SpeakerStore(cfg.db_path, model_name=self.embedder.model_name)
        # STT + LLM start sleeping (0 MiB VRAM) and wake automatically on use!
        self.whisper = SttEngine(cfg)
        self.llama = ManagedLlamaServer(
            cfg,
            get_gpu_layers=lambda: self.whisper.active_preset.llm_gpu_layers,
        )
        self.router = LlmPriorityRouter(cfg, self.llama)
        self.translator = LocalTranslator(cfg, self.llama, router=self.router)
        self.polish = PolishCoordinator(
            cfg=cfg,
            vad=self.vad,
            stt=self.whisper,
            embedder=self.embedder,
            speakers=self.speakers,
            llama=self.llama,
            router=self.router,
        )
        self.dictation = DictationService(
            cfg=cfg,
            vad=self.vad,
            stt=self.whisper,
            router=self.router,
        )
        self.active_sessions: Dict[str, StreamingPipeline] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.whisper.add_status_listener(self._on_stt_status)

    def _on_stt_status(self, state: str, preset: SttPreset, detail: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        payload = {
            "type": "stt_status",
            "state": state,
            "stt_preset": preset.id,
            "stt_model": preset.model_name,
            "detail": detail,
        }
        loop.call_soon_threadsafe(self._schedule_broadcast, payload)

    def _schedule_broadcast(self, payload: dict) -> None:
        for pipe in list(self.active_sessions.values()):
            asyncio.create_task(pipe.send_json(payload))

    async def switch_stt_preset(
        self,
        preset_or_model: str,
        wake_if_loaded: bool = True,
    ) -> tuple[SttPreset, bool]:
        pid = resolve_stt_preset_id(preset_or_model, default="")
        if not pid or pid not in STT_PRESETS:
            raise ValueError(f"Unknown STT preset '{preset_or_model}'")
        target = STT_PRESETS[pid]
        # Ensure llama-server respects the VRAM budget of the new STT preset (0-cost no-op when LLM is sleeping).
        await self.llama.ensure_vram_budget(target.llm_gpu_layers)
        return await asyncio.to_thread(self.whisper.set_preset, pid, wake_if_loaded)


runtime: Optional[ServerRuntime] = None


async def gpu_idle_watchdog() -> None:
    """Unload STT and LLM workers back to 0 MiB VRAM after `gpu_idle_unload_s` idle."""
    while True:
        await asyncio.sleep(20.0)
        if runtime is None:
            continue
        idle_limit = runtime.cfg.gpu_idle_unload_s
        if idle_limit <= 0:
            continue
        now = time.monotonic()

        if runtime.active_sessions:
            # While a live meeting is actively streaming audio, keep models warm across normal
            # quiet periods (default 15 min) so quiet screen-shares never trigger 3-5s mid-meeting
            # cold-wake stalls! Still auto-unloads abandoned/forgotten sessions back to 0 MiB VRAM.
            active_limit = max(idle_limit, runtime.cfg.active_session_idle_unload_s)
            latest_audio = max(
                (p.last_audio_at for p in runtime.active_sessions.values()),
                default=0.0,
            )
            latest_speech = max(
                (p.last_speech_at for p in runtime.active_sessions.values()),
                default=0.0,
            )
            audio_alive = (now - latest_audio) < idle_limit
            if audio_alive and (now - latest_speech) < active_limit:
                continue

        if runtime.whisper.is_loaded and (now - runtime.whisper.last_used) >= idle_limit:
            await asyncio.to_thread(runtime.whisper.unload)
        if runtime.dictation.cpu_worker.is_loaded and (now - runtime.dictation.cpu_worker.last_used) >= idle_limit:
            await asyncio.to_thread(runtime.dictation.unload_idle_cpu)
        if runtime.llama.is_running and (now - runtime.llama.last_used) >= idle_limit:
            await runtime.llama.stop()
        if (
            runtime.text_embedder.is_loaded
            and runtime.cfg.embed_idle_unload_s > 0
            and (now - runtime.text_embedder.last_used) >= runtime.cfg.embed_idle_unload_s
        ):
            await asyncio.to_thread(runtime.text_embedder.unload)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    cfg = load_config()
    runtime = ServerRuntime(cfg)
    runtime.attach_loop(asyncio.get_running_loop())
    watchdog = asyncio.create_task(gpu_idle_watchdog())
    logger.info(
        "OneTrueDutchie private GPU server ready on %s:%d (0-VRAM idle sleep=%ds, preset=%s, speaker=%s)",
        cfg.host,
        cfg.port,
        cfg.gpu_idle_unload_s,
        runtime.whisper.active_preset.id,
        cfg.speaker_model,
    )
    yield
    watchdog.cancel()
    if runtime:
        await asyncio.to_thread(runtime.whisper.unload)
        await asyncio.to_thread(runtime.dictation.unload_idle_cpu)
        await asyncio.to_thread(runtime.text_embedder.unload)
        await runtime.llama.stop()
        await runtime.translator.close()
        await runtime.router.close()


app = FastAPI(title="OneTrueDutchie Private GPU Server", version="2.2.2", lifespan=lifespan)


def verify_token_value(token: Optional[str]) -> bool:
    assert runtime is not None
    expected = runtime.cfg.api_token
    if not expected:
        return True
    if not token:
        return False
    return hmac.compare_digest(token.strip(), expected)


async def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
    assert runtime is not None
    if not runtime.cfg.api_token:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if not verify_token_value(token):
        raise HTTPException(status_code=403, detail="Invalid API token")


def query_gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                return {
                    "name": parts[0],
                    "vram_used_mib": int(parts[1]),
                    "vram_total_mib": int(parts[2]),
                    "utilization_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                }
    except Exception:
        pass
    return {"name": "CPU/Unknown", "vram_used_mib": 0, "vram_total_mib": 0, "utilization_pct": 0, "temp_c": 0}


@app.get("/healthz")
async def healthz():
    """Lightweight container liveness probe (non-waking, 0 MiB VRAM)."""
    return {"ok": True}


@app.get("/v1/health", dependencies=[Depends(require_auth)])
async def health():
    """Non-waking health check — never loads GPU models when sleeping."""
    assert runtime is not None
    preset = runtime.whisper.active_preset
    stt_loaded = runtime.whisper.is_loaded
    stt_loading = runtime.whisper.is_loading
    llm_loaded = runtime.llama.is_running
    gpu = await asyncio.to_thread(query_gpu_stats)
    gpu_state = "active" if (stt_loaded or llm_loaded) else "sleeping"
    return {
        "ok": True,
        "version": "2.2.2",
        "gpu_state": gpu_state,
        "stt_loaded": stt_loaded,
        "stt_loading": stt_loading,
        "stt_preset": preset.id,
        "stt_model": preset.model_name,
        "stt_device": preset.device,
        "available_stt_models": runtime.whisper.list_models_public(),
        "llm_loaded": llm_loaded,
        "llm_gpu_layers": runtime.llama.active_ngl if llm_loaded else runtime.llama.target_gpu_layers(),
        "idle_unload_s": runtime.cfg.gpu_idle_unload_s,
        "speaker_model": runtime.cfg.speaker_model,
        "smart_turn_enabled": runtime.smart_turn.available,
        "embed_model": runtime.cfg.embed_model_repo,
        "polish_active": runtime.polish.active_meeting_id,
        "llm_ok": True,
        "llm_model": runtime.cfg.llm_model_name,
        "gpu": gpu,
        "speakers_count": len(runtime.speakers.list_profiles()),
        "active_sessions": len(runtime.active_sessions),
    }


@app.get("/v1/stt/models", dependencies=[Depends(require_auth)])
async def list_stt_models():
    """Non-waking catalog of curated STT presets (0 MiB VRAM invariant)."""
    assert runtime is not None
    return {
        "active_preset": runtime.whisper.active_preset.id,
        "stt_loaded": runtime.whisper.is_loaded,
        "models": runtime.whisper.list_models_public(),
    }


class SwitchSttModelReq(BaseModel):
    preset: Optional[str] = None
    model: Optional[str] = None


@app.post("/v1/stt/model", dependencies=[Depends(require_auth)])
async def switch_stt_model(req: SwitchSttModelReq):
    """Switch active STT preset. NEVER wakes GPU when sleeping (preserves 0 MiB idle VRAM)."""
    assert runtime is not None
    requested = (req.preset or req.model or "").strip()
    if not requested:
        raise HTTPException(status_code=400, detail="Missing 'preset' field")
    try:
        # When sleeping (not loaded), switch_stt_preset will NOT spawn any worker!
        preset, reloaded = await runtime.switch_stt_preset(requested, wake_if_loaded=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed switching STT model: {exc}")

    gpu_state = "active" if (runtime.whisper.is_loaded or runtime.llama.is_running) else "sleeping"
    return {
        "ok": True,
        "preset": preset.id,
        "model": preset.model_name,
        "gpu_state": gpu_state,
        "reloaded": reloaded,
    }


class WarmupReq(BaseModel):
    stt: bool = True
    llm: bool = True
    preset: Optional[str] = None


@app.post("/v1/gpu/warmup", dependencies=[Depends(require_auth)])
async def gpu_warmup(req: WarmupReq):
    assert runtime is not None
    if req.preset:
        try:
            await runtime.switch_stt_preset(req.preset, wake_if_loaded=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    tasks = []
    if req.stt:
        await runtime.llama.ensure_vram_budget(runtime.whisper.active_preset.llm_gpu_layers)
        tasks.append(asyncio.to_thread(runtime.whisper.ensure_loaded))
    if req.llm:
        tasks.append(runtime.llama.ensure_running())
    if tasks:
        await asyncio.gather(*tasks)
    return await health()


@app.post("/v1/gpu/unload", dependencies=[Depends(require_auth)])
async def gpu_unload():
    """Immediately release 100% of GPU VRAM (0 MiB idle) and STT model RAM."""
    assert runtime is not None
    if runtime.active_sessions:
        raise HTTPException(status_code=409, detail="Stop active meeting before unloading GPU")
    stt_freed = await asyncio.to_thread(runtime.whisper.unload)
    llm_freed = await runtime.llama.stop()
    await asyncio.sleep(0.3)
    gpu = await asyncio.to_thread(query_gpu_stats)
    return {
        "unloaded": True,
        "stt_freed": stt_freed,
        "llm_freed": llm_freed,
        "gpu": gpu,
    }


# ---------- Speaker Voiceprint API ----------


class EnrollSpeakerReq(BaseModel):
    name: str
    audio_b64: str
    is_self: bool = False
    color: Optional[str] = None
    target_profile_id: Optional[str] = None


class AssignSpeakerReq(BaseModel):
    session_id: Optional[str] = None
    segment_ids: List[str] = []
    cluster_id: Optional[str] = None
    target_profile_id: Optional[str] = None
    new_name: Optional[str] = None
    is_self: Optional[bool] = None
    color: Optional[str] = None
    remember: bool = True


class UpdateSpeakerReq(BaseModel):
    name: Optional[str] = None
    color: Optional[str] = None
    is_self: Optional[bool] = None


class MergeSpeakerReq(BaseModel):
    source_id: str
    target_id: str


class ReidentifySessionReq(BaseModel):
    session_id: str
    audio_mode: Optional[str] = "call"


class EnrollFromSessionReq(BaseModel):
    session_id: str
    channel: Optional[str] = None
    cluster_id: Optional[str] = None
    name: Optional[str] = None
    is_self: Optional[bool] = None
    color: Optional[str] = None
    target_profile_id: Optional[str] = None


@app.get("/v1/speakers", dependencies=[Depends(require_auth)])
async def list_speakers():
    assert runtime is not None
    return {"speakers": [p.to_public_dict() for p in runtime.speakers.list_profiles()]}


@app.post("/v1/speakers/enroll", dependencies=[Depends(require_auth)])
async def enroll_speaker(req: EnrollSpeakerReq):
    assert runtime is not None
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Speaker name is required")
    try:
        pcm = base64.b64decode(req.audio_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    n = len(pcm) // 2
    if n < 8000:
        raise HTTPException(status_code=400, detail="Audio clip too short (need at least 1.5s of speech)")
    audio = np.frombuffer(pcm[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0

    full_emb, voiced_s = await asyncio.to_thread(runtime.embedder.extract, audio, True, 0.8)
    if full_emb is None:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough clear speech detected ({voiced_s:.1f}s voiced). Speak for 3–5 seconds.",
        )

    embs = [full_emb]
    if audio.size >= 16000 * 4:
        mid = audio.size // 2
        for sub in (audio[:mid], audio[mid:]):
            e_sub, _ = await asyncio.to_thread(runtime.embedder.extract, sub, True, 0.8)
            if e_sub is not None:
                embs.append(e_sub)

    profile = runtime.speakers.create_or_update_profile(
        embeddings=embs,
        target_profile_id=req.target_profile_id,
        name=req.name.strip(),
        color=req.color,
        is_self=req.is_self,
    )
    return {"speaker": profile.to_public_dict(), "voiced_secs": round(voiced_s, 2)}


@app.post("/v1/speakers/assign", dependencies=[Depends(require_auth)])
async def assign_speaker(req: AssignSpeakerReq):
    assert runtime is not None
    if not req.target_profile_id and not (req.new_name and req.new_name.strip()):
        raise HTTPException(status_code=400, detail="Provide target_profile_id or new_name")

    samples = runtime.speakers.get_segment_embeddings(
        session_id=req.session_id,
        segment_ids=req.segment_ids or None,
        cluster_id=req.cluster_id,
    )
    # Reject noisy/handoff outliers when learning from 3+ segments so voiceprints stay crisp.
    embs = (
        select_inlier_embeddings(samples, min_cosine=0.45)
        if len(samples) >= 3
        else [e for e, _ in samples]
    )

    if req.remember and embs:
        profile = runtime.speakers.create_or_update_profile(
            embeddings=embs,
            target_profile_id=req.target_profile_id,
            name=req.new_name,
            color=req.color,
            is_self=req.is_self,
        )
    elif req.target_profile_id:
        profile = runtime.speakers.get_profile(req.target_profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Target speaker not found")
    else:
        return {
            "speaker": {
                "id": None,
                "name": (req.new_name or "Speaker").strip(),
                "color": req.color or runtime.speakers.next_color(),
                "is_self": bool(req.is_self),
                "sample_count": 0,
            },
            "learned_samples": 0,
            "cluster_id": req.cluster_id,
        }

    resolved_cluster_id = req.cluster_id or f"profile_{profile.id}"
    if req.session_id:
        pipe = runtime.active_sessions.get(req.session_id)
        if req.cluster_id:
            if pipe is not None:
                await pipe.apply_profile_update(req.cluster_id, profile)
        elif req.segment_ids:
            if pipe is not None:
                resolved_cluster_id = await pipe.apply_segment_split(req.segment_ids, profile)
            else:
                runtime.speakers.reassign_segment_ids_cluster(
                    req.session_id, req.segment_ids, resolved_cluster_id
                )

    return {
        "speaker": profile.to_public_dict(),
        "learned_samples": len(embs) if req.remember else 0,
        "cluster_id": resolved_cluster_id,
    }


@app.post("/v1/speakers/reidentify", dependencies=[Depends(require_auth)])
async def reidentify_session_speakers(req: ReidentifySessionReq):
    """Retroactively re-identify all stored segments for a session against current SpeakerStore (CPU-only, 0 MiB VRAM)."""
    assert runtime is not None
    session_id = req.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    audio_mode = req.audio_mode if req.audio_mode in ("call", "room") else "call"
    updates = await asyncio.to_thread(
        reidentify_session,
        session_id,
        runtime.speakers,
        runtime.embedder,
        runtime.cfg,
        audio_mode,
    )
    matched_segments = sum(1 for u in updates.values() if u.get("speaker_profile_id") is not None)
    return {
        "ok": True,
        "session_id": session_id,
        "matched_segments": matched_segments,
        "updates": updates,
    }


@app.post("/v1/speakers/enroll_from_session", dependencies=[Depends(require_auth)])
async def enroll_speaker_from_session(req: EnrollFromSessionReq):
    """Enroll or update a persistent voiceprint from clean inlier embeddings recorded in a session (CPU-only, 0 MiB VRAM)."""
    assert runtime is not None
    session_id = req.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")

    rows = await asyncio.to_thread(runtime.speakers.get_session_embeddings_ordered, session_id)
    req_channel = req.channel.strip().lower() if req.channel and req.channel.strip() else None
    req_cluster = req.cluster_id.strip() if req.cluster_id and req.cluster_id.strip() else None
    if req_channel is None and req_cluster is None:
        req_channel = "mic"

    if req.is_self is not None:
        effective_is_self = bool(req.is_self)
    else:
        effective_is_self = req_cluster is None and req_channel == "mic"

    if req_cluster is not None:
        filtered = [
            r for r in rows if r[1] == req_cluster and (req_channel is None or r[2] == req_channel)
        ]
    else:
        ch_rows = [r for r in rows if r[2] == req_channel]
        if effective_is_self and req_channel == "mic":
            self_rows = [r for r in ch_rows if r[1] == "mic_self"]
            filtered = self_rows if any(r[4] >= 1.0 for r in self_rows) else ch_rows
        else:
            filtered = ch_rows

    candidates = [(r[3], r[4]) for r in filtered if r[4] >= 1.5]
    if not candidates:
        candidates = [(r[3], r[4]) for r in filtered if r[4] >= 1.0]
    if not candidates:
        raise HTTPException(
            status_code=400,
            detail="Not enough clear voiced speech samples in this session to enroll (need at least 1.0s voiced speech).",
        )

    inliers = await asyncio.to_thread(select_inlier_embeddings, candidates, 0.50)
    if not inliers:
        raise HTTPException(
            status_code=400,
            detail="Could not extract consistent voiceprint samples from this session.",
        )

    clean_name = req.name.strip() if req.name and req.name.strip() else None
    target_id = req.target_profile_id
    if target_id is None and effective_is_self:
        named_match = None
        if clean_name:
            for p in runtime.speakers.list_profiles():
                if p.name.strip().lower() == clean_name.lower():
                    named_match = p
                    break
        if named_match is not None:
            target_id = named_match.id
        else:
            existing_self = runtime.speakers.get_self_profile()
            if existing_self is not None:
                target_id = existing_self.id

    profile = await asyncio.to_thread(
        runtime.speakers.create_or_update_profile,
        embeddings=inliers,
        target_profile_id=target_id,
        name=clean_name,
        color=req.color,
        is_self=effective_is_self,
    )

    pipe = runtime.active_sessions.get(session_id)
    if pipe is not None:
        target_cluster = req_cluster or ("mic_self" if effective_is_self else None)
        if target_cluster:
            await pipe.apply_profile_update(target_cluster, profile)

    return {
        "speaker": profile.to_public_dict(),
        "learned_samples": len(inliers),
    }


@app.patch("/v1/speakers/{speaker_id}", dependencies=[Depends(require_auth)])
async def update_speaker(speaker_id: str, req: UpdateSpeakerReq):
    assert runtime is not None
    try:
        profile = runtime.speakers.update_metadata(
            speaker_id, name=req.name, color=req.color, is_self=req.is_self
        )
        return {"speaker": profile.to_public_dict()}
    except KeyError:
        raise HTTPException(status_code=404, detail="Speaker not found")


@app.post("/v1/speakers/merge", dependencies=[Depends(require_auth)])
async def merge_speakers(req: MergeSpeakerReq):
    assert runtime is not None
    try:
        merged = runtime.speakers.merge_profiles(req.source_id, req.target_id)
        return {"speaker": merged.to_public_dict()}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/v1/speakers/{speaker_id}", dependencies=[Depends(require_auth)])
async def delete_speaker(speaker_id: str):
    assert runtime is not None
    ok = runtime.speakers.delete_profile(speaker_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Speaker not found")
    return {"deleted": True}


# ---------- v2.0 Live Pulse, Live Rescue, Preemptible Polish & CPU Embeddings ----------


class LivePulseReq(BaseModel):
    session_id: Optional[str] = None
    segments: List[dict] = []
    target_language: str = "English"
    prev_topic: Optional[str] = None
    glossary_terms: List[str] = []


class LiveRescueReq(BaseModel):
    session_id: Optional[str] = None
    mode: str = "ask"
    question: Optional[str] = None
    segments: List[dict] = []
    history: List[dict] = []
    target_language: str = "English"
    glossary_terms: List[str] = []


class DictateReq(BaseModel):
    audio_b64: str
    sample_rate: int = 16000
    format: Literal["pcm_s16le", "wav"] = "pcm_s16le"
    mode: Literal["raw", "clean", "translate"] = "clean"
    target_language: str = "English"
    app_name: str = ""
    app_bundle: str = ""
    allowed_languages: List[str] = []
    glossary_terms: List[str] = []
    use_cpu_when_idle: bool = True


class EmbedReq(BaseModel):
    texts: List[str]
    model: Optional[str] = None
    input_type: Literal["none", "query", "passage"] = "none"


@app.post("/v1/live/pulse", dependencies=[Depends(require_auth)])
async def live_pulse(req: LivePulseReq):
    """P2 abortable lazy rolling 2-3 line live pulse (yields immediately to P0/P1 with HTTP 429)."""
    assert runtime is not None
    try:
        return await runtime.router.live_pulse(
            segments=req.segments,
            target_language=req.target_language,
            prev_topic=req.prev_topic,
            glossary_terms=req.glossary_terms,
        )
    except LlmBusyError:
        raise HTTPException(status_code=429, detail="llm_busy_higher_priority")
    except Exception as exc:
        logger.warning("Live pulse failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Live pulse error: {exc}")


@app.post("/v1/live/rescue", dependencies=[Depends(require_auth)])
async def live_rescue(req: LiveRescueReq):
    """P0 Slot-0 pinned interactive rescue (`catch_up` | `explain_last` | `draft_reply` | `ask`)."""
    assert runtime is not None
    try:
        return await runtime.router.live_rescue(
            mode=req.mode,
            segments=req.segments,
            target_language=req.target_language,
            question=req.question,
            history=req.history,
            glossary_terms=req.glossary_terms,
        )
    except Exception as exc:
        logger.warning("Live rescue failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Live rescue error: {exc}")


@app.post("/v1/dictate", dependencies=[Depends(require_auth)])
async def dictate_audio(req: DictateReq):
    """System-wide private dictation ("Dutchie Flow") — idle CPU 0-VRAM or warm meeting STT + P0 LLM."""
    assert runtime is not None
    try:
        return await runtime.dictation.dictate(
            audio_b64=req.audio_b64,
            sample_rate=req.sample_rate,
            audio_format=req.format,
            mode=req.mode,
            target_language=req.target_language,
            app_name=req.app_name,
            app_bundle=req.app_bundle,
            allowed_languages=req.allowed_languages,
            glossary_terms=req.glossary_terms,
            use_cpu_when_idle=req.use_cpu_when_idle,
            has_active_sessions=bool(runtime.active_sessions),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.warning("Dictate endpoint error (%s)", type(exc).__name__)
        raise HTTPException(status_code=502, detail=f"Dictation error: {type(exc).__name__}")


@app.post("/v1/embed", dependencies=[Depends(require_auth)])
async def embed_texts(req: EmbedReq):
    """Ungated CPU ONNX multilingual text embeddings (384-dim L2-normalized, 0 MiB VRAM)."""
    assert runtime is not None
    if not req.texts:
        return {"model": runtime.cfg.embed_model_repo, "dim": 384, "vectors": []}
    if len(req.texts) > 256:
        raise HTTPException(status_code=400, detail="Maximum 256 texts per /v1/embed request")
    try:
        model_name, dim, vectors = await asyncio.to_thread(
            runtime.text_embedder.embed,
            req.texts,
            req.input_type,
        )
        return {"model": model_name, "dim": dim, "vectors": vectors}
    except Exception as exc:
        logger.warning("Embedding request failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Embedding error: {exc}")


@app.post("/v1/meetings/{meeting_id}/polish", dependencies=[Depends(require_auth)])
async def polish_meeting(
    meeting_id: str,
    metadata: str = Form(default="{}"),
    audio: Optional[UploadFile] = File(default=None),
):
    """Preemptible post-call polish (streams upload directly to tempfile, 0 MiB idle VRAM)."""
    assert runtime is not None
    if runtime.active_sessions:
        raise HTTPException(status_code=409, detail="live_session_active")
    try:
        meta_obj = json.loads(metadata or "{}")
        if not isinstance(meta_obj, dict):
            meta_obj = {}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid metadata JSON: {exc}")

    tmp_path: Optional[Path] = None
    try:
        if audio is not None:
            raw_name = audio.filename or "audio.m4a"
            suffix = Path(raw_name).suffix.lower() or ".m4a"
            if suffix not in (".m4a", ".mp4", ".opus", ".ogg", ".wav", ".flac", ".mp3", ".webm"):
                suffix = ".m4a"
            fd, tmp_name = tempfile.mkstemp(prefix="dutchie_upload_", suffix=suffix)
            tmp_path = Path(tmp_name)
            total_written = 0
            max_bytes = 250 * 1024 * 1024  # 250 MiB safety cap (~10+ hrs Opus / ~6+ hrs AAC)
            with os.fdopen(fd, "wb") as out_f:
                while True:
                    chunk = await audio.read(1024 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise HTTPException(status_code=413, detail="Uploaded audio exceeds 250 MiB cap")
                    out_f.write(chunk)
            await audio.close()

        return await runtime.polish.run_polish(
            meeting_id=meeting_id,
            audio_path=tmp_path,
            metadata=meta_obj,
            has_live_sessions=bool(runtime.active_sessions),
        )
    except PolishCancelledError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except RuntimeError as exc:
        code = 409 if str(exc) in ("live_session_active", "polish_already_running") else 500
        raise HTTPException(status_code=code, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Polish failed for %s: %s", meeting_id, exc)
        raise HTTPException(status_code=500, detail=f"Polish error: {exc}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


@app.delete("/v1/meetings/{meeting_id}/polish", dependencies=[Depends(require_auth)])
async def cancel_polish(meeting_id: str):
    """Cancel an in-flight polish job cleanly."""
    assert runtime is not None
    cancelled = runtime.polish.cancel(meeting_id, reason="cancelled_by_client")
    return {"ok": True, "meeting_id": meeting_id, "cancelled": cancelled}


# ---------- On-Demand OpenAI-Compatible Local GPU LLM Proxy ----------


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
async def proxy_chat_completions(request: Request):
    """Wakes local GPU llama-server on demand and proxies chat/summary/clean requests."""
    assert runtime is not None
    await runtime.llama.ensure_running()
    runtime.llama.touch()

    body = await request.json()
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    if not body.get("model") or body.get("model") in ("default", "local", "local-gpu"):
        body["model"] = runtime.cfg.llm_model_name

    is_stream = bool(body.get("stream", False))
    target_url = f"{runtime.cfg.llm_base_url.rstrip('/')}/chat/completions"

    if not is_stream:
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)) as client:
                    r = await client.post(target_url, json=body)
                    if r.status_code >= 500 and attempt == 0:
                        await runtime.llama.restart(reason=f"HTTP {r.status_code}")
                        continue
                    runtime.llama.touch()
                    return JSONResponse(status_code=r.status_code, content=r.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 0:
                    logger.warning("Chat proxy failed (%s); restarting local LLM", type(exc).__name__)
                    await runtime.llama.restart(reason=type(exc).__name__)
                    continue
                raise HTTPException(status_code=502, detail=f"Local LLM error ({type(exc).__name__}): {exc}")

    async def sse_gen():
        for attempt in range(2):
            emitted = False
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)) as client:
                    async with client.stream("POST", target_url, json=body) as r:
                        if r.status_code >= 500 and attempt == 0:
                            await runtime.llama.restart(reason=f"SSE HTTP {r.status_code}")
                            continue
                        if r.status_code >= 400:
                            err_text = await r.aread()
                            yield f"data: {json.dumps({'error': err_text.decode('utf-8', 'ignore')})}\n\n"
                            return
                        async for chunk in r.aiter_bytes():
                            emitted = True
                            runtime.llama.touch()
                            yield chunk
                        return
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 0 and not emitted:
                    logger.warning("Streaming chat proxy failed (%s); restarting local LLM", type(exc).__name__)
                    await runtime.llama.restart(reason=type(exc).__name__)
                    continue
                yield f"data: {json.dumps({'error': f'Local LLM error ({type(exc).__name__}): {exc}'})}\n\n"
                return

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


@app.get("/v1/models", dependencies=[Depends(require_auth)])
async def proxy_models():
    assert runtime is not None
    return {
        "object": "list",
        "data": [{"id": runtime.cfg.llm_model_name, "object": "model"}],
    }


# ---------- Live Transcription + Speaker Fingerprinting WebSocket ----------


@app.websocket("/v1/transcribe")
async def ws_transcribe(ws: WebSocket):
    assert runtime is not None
    auth_header = ws.headers.get("authorization", "")
    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
    elif "token" in ws.query_params:
        token = ws.query_params["token"]

    if not verify_token_value(token):
        await ws.close(code=4401, reason="Unauthorized")
        return

    await ws.accept()
    send_lock = asyncio.Lock()

    async def send_json(obj: dict) -> None:
        async with send_lock:
            try:
                await ws.send_text(json.dumps(obj))
            except Exception:
                pass

    pipeline: Optional[StreamingPipeline] = None
    session_id: Optional[str] = None

    try:
        first = await asyncio.wait_for(ws.receive(), timeout=15.0)
        if first["type"] == "websocket.disconnect":
            return

        scfg = SessionConfig(session_id="default")
        initial_audio: Optional[bytes] = None
        if "text" in first and first["text"]:
            msg = json.loads(first["text"])
            req_model = msg.get("stt_model") or msg.get("stt_preset")
            raw_allowed = msg.get("allowed_languages")
            allowed_languages = normalize_allowed_languages(
                raw_allowed if isinstance(raw_allowed, list) else []
            )
            scfg = SessionConfig(
                session_id=str(msg.get("session_id") or f"sess_{int(time.time())}"),
                channels=int(msg.get("channels", 2)),
                sample_rate=int(msg.get("sample_rate", 16000)),
                audio_mode=str(msg.get("audio_mode", "call")),
                source_language=str(msg.get("source_language", "auto")),
                target_language=str(msg.get("target_language", "English")),
                translate=bool(msg.get("translate", True)),
                keywords=list(msg.get("keywords") or []),
                allowed_languages=allowed_languages,
                attendee_names=list(msg.get("attendee_names") or []),
                glossary_terms=list(msg.get("glossary_terms") or []),
                context_terms=list(msg.get("context_terms") or []),
                stt_model=str(req_model).strip() if req_model else None,
            )
        elif "bytes" in first and first["bytes"]:
            initial_audio = first["bytes"]

        # Preempt any in-flight post-call polish immediately so live meetings ALWAYS win!
        runtime.polish.preempt_all(reason="live_session_started")
        if runtime.dictation.cpu_worker.is_loaded:
            await asyncio.to_thread(runtime.dictation.unload_idle_cpu)

        # Apply requested STT preset before waking worker (fallback cleanly if invalid).
        if scfg.stt_model:
            pid = resolve_stt_preset_id(scfg.stt_model, default="")
            if pid and pid != runtime.whisper.active_preset.id:
                try:
                    await runtime.switch_stt_preset(pid, wake_if_loaded=False)
                except Exception as exc:
                    logger.warning("Ignoring invalid session stt_model=%r: %s", scfg.stt_model, exc)

        session_id = scfg.session_id
        pipeline = StreamingPipeline(
            session_cfg=scfg,
            server_cfg=runtime.cfg,
            vad_model=runtime.vad,
            whisper=runtime.whisper,
            speaker_store=runtime.speakers,
            embedder=runtime.embedder,
            translator=runtime.translator,
            send_json=send_json,
            smart_turn=runtime.smart_turn,
        )
        runtime.active_sessions[session_id] = pipeline

        preset = runtime.whisper.active_preset
        already_loaded = runtime.whisper.is_loaded
        gpu = await asyncio.to_thread(query_gpu_stats)
        await send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "stt_preset": preset.id,
                "stt_model": preset.model_name,
                "stt_loaded": already_loaded,
                "llm_model": runtime.cfg.llm_model_name,
                "gpu": gpu.get("name", "GPU"),
                "known_speakers": len(runtime.speakers.list_profiles()),
            }
        )

        # Wake STT worker immediately in background (streams `stt_status` waking/downloading/ready);
        # LLM wakes lazily ONLY if a non-target-language utterance actually needs translation!
        async def _wake_stt_bg() -> None:
            try:
                await runtime.llama.ensure_vram_budget(runtime.whisper.active_preset.llm_gpu_layers)
                if runtime.whisper.is_loaded:
                    p = runtime.whisper.active_preset
                    await send_json(
                        {
                            "type": "stt_status",
                            "state": "ready",
                            "stt_preset": p.id,
                            "stt_model": p.model_name,
                            "detail": f"{p.label} ready",
                        }
                    )
                else:
                    await asyncio.to_thread(runtime.whisper.ensure_loaded)
            except Exception as exc:
                logger.warning("Background STT wake failed: %s", exc)

        asyncio.create_task(_wake_stt_bg())

        if initial_audio:
            await pipeline.ingest_pcm(initial_audio)

        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                await pipeline.ingest_pcm(msg["bytes"])
            elif "text" in msg and msg["text"]:
                try:
                    cmd = json.loads(msg["text"])
                except Exception:
                    continue
                ctype = cmd.get("type")
                if ctype == "update_config":
                    pipeline.update_config(cmd)
                    req_model = cmd.get("stt_model") or cmd.get("stt_preset")
                    if req_model:
                        pid = resolve_stt_preset_id(str(req_model), default="")
                        if pid and pid != runtime.whisper.active_preset.id:
                            async def _hot_switch(target_pid: str) -> None:
                                try:
                                    await runtime.switch_stt_preset(target_pid, wake_if_loaded=True)
                                    if not runtime.whisper.is_loaded:
                                        await asyncio.to_thread(runtime.whisper.ensure_loaded)
                                except Exception as exc:
                                    logger.warning("WS hot-switch to %s failed: %s", target_pid, exc)

                            asyncio.create_task(_hot_switch(pid))
                elif ctype == "ping":
                    await send_json({"type": "pong", "ts": time.time()})
                elif ctype == "flush":
                    await pipeline.flush_all()
                elif ctype == "close":
                    await pipeline.flush_all()
                    break
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WS session %s ended with error: %s", session_id, exc)
    finally:
        if session_id and runtime.active_sessions.get(session_id) is pipeline:
            runtime.active_sessions.pop(session_id, None)
        if pipeline is not None:
            await pipeline.close()
