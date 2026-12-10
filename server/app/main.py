"""FastAPI + WebSocket server for OneTrueDutchie private GPU backend."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import httpx
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from .config import ServerConfig, load_config
from .pipeline import SessionConfig, StreamingPipeline
from .speakers import SpeakerEmbedder, SpeakerStore
from .stt import WhisperEngine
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
        self.vad = SileroVadModel(cfg.silero_vad_path)
        self.embedder = SpeakerEmbedder(cfg.wespeaker_path, self.vad)
        self.speakers = SpeakerStore(cfg.db_path)
        self.whisper = WhisperEngine(cfg)
        self.translator = LocalTranslator(cfg)
        self.active_sessions: Dict[str, StreamingPipeline] = {}


runtime: Optional[ServerRuntime] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    cfg = load_config()
    runtime = ServerRuntime(cfg)
    logger.info("OneTrueDutchie private GPU server ready on %s:%d", cfg.host, cfg.port)
    yield
    if runtime:
        await runtime.translator.close()


app = FastAPI(title="OneTrueDutchie Private GPU Server", version="1.0.0", lifespan=lifespan)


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


@app.get("/v1/health", dependencies=[Depends(require_auth)])
async def health():
    assert runtime is not None
    llm_ok, llm_model = await runtime.translator.health()
    gpu = await asyncio.to_thread(query_gpu_stats)
    return {
        "ok": True,
        "version": "1.0.0",
        "stt_model": runtime.cfg.whisper_model,
        "stt_device": runtime.cfg.whisper_device,
        "llm_ok": llm_ok,
        "llm_model": llm_model,
        "gpu": gpu,
        "speakers_count": len(runtime.speakers.list_profiles()),
        "active_sessions": len(runtime.active_sessions),
    }


# ---------- Speaker Voiceprint API ----------


class EnrollSpeakerReq(BaseModel):
    name: str
    audio_b64: str  # 16 kHz mono Int16 LE PCM encoded in base64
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

    # Extract embeddings from the whole clip AND 2-second sub-windows for a richer exemplar bank.
    full_emb, voiced_s = await asyncio.to_thread(
        runtime.embedder.extract, audio, True, 0.8
    )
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
    """Learn/update a persistent speaker voiceprint from meeting segment embeddings."""
    assert runtime is not None
    if not req.target_profile_id and not (req.new_name and req.new_name.strip()):
        raise HTTPException(status_code=400, detail="Provide target_profile_id or new_name")

    samples = runtime.speakers.get_segment_embeddings(
        session_id=req.session_id,
        segment_ids=req.segment_ids or None,
        cluster_id=req.cluster_id,
    )
    embs = [e for e, _ in samples]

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
        # No embeddings available yet (e.g. very short clip); return ephemeral descriptor.
        return {
            "speaker": {
                "id": None,
                "name": (req.new_name or "Speaker").strip(),
                "color": req.color or runtime.speakers.next_color(),
                "is_self": bool(req.is_self),
                "sample_count": 0,
            },
            "learned_samples": 0,
        }

    # If the session is currently live, propagate immediately into its tracker!
    if req.session_id and req.cluster_id:
        pipe = runtime.active_sessions.get(req.session_id)
        if pipe is not None:
            await pipe.apply_profile_update(req.cluster_id, profile)

    return {
        "speaker": profile.to_public_dict(),
        "learned_samples": len(embs) if req.remember else 0,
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


# ---------- OpenAI-Compatible Local GPU LLM Proxy ----------


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
async def proxy_chat_completions(request: Request):
    """Transparent proxy to local GPU llama-server for Summary, Chat, and Cleaned Export."""
    assert runtime is not None
    body = await request.json()
    # Force disable thinking if using Qwen3 so responses stay fast & clean.
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    if not body.get("model") or body.get("model") in ("default", "local", "local-gpu"):
        body["model"] = runtime.cfg.llm_model_name

    is_stream = bool(body.get("stream", False))
    target_url = f"{runtime.cfg.llm_base_url.rstrip('/')}/chat/completions"

    if not is_stream:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
            r = await client.post(target_url, json=body)
            return JSONResponse(status_code=r.status_code, content=r.json())

    async def sse_gen():
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
            async with client.stream("POST", target_url, json=body) as r:
                if r.status_code >= 400:
                    err_text = await r.aread()
                    yield f"data: {json.dumps({'error': err_text.decode('utf-8', 'ignore')})}\n\n"
                    return
                async for chunk in r.aiter_bytes():
                    yield chunk

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


@app.get("/v1/models", dependencies=[Depends(require_auth)])
async def proxy_models():
    assert runtime is not None
    ok, model = await runtime.translator.health()
    return {
        "object": "list",
        "data": [{"id": model if ok else runtime.cfg.llm_model_name, "object": "model"}],
    }


# ---------- Live Transcription + Speaker Fingerprinting WebSocket ----------


@app.websocket("/v1/transcribe")
async def ws_transcribe(ws: WebSocket):
    assert runtime is not None
    # Authenticate via Authorization header or ?token= query parameter.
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
        # Expect initial config message (or synthesize default if binary arrives first).
        first = await asyncio.wait_for(ws.receive(), timeout=15.0)
        if first["type"] == "websocket.disconnect":
            return

        scfg = SessionConfig(session_id="default")
        initial_audio: Optional[bytes] = None
        if "text" in first and first["text"]:
            msg = json.loads(first["text"])
            scfg = SessionConfig(
                session_id=str(msg.get("session_id") or f"sess_{int(time.time())}"),
                channels=int(msg.get("channels", 2)),
                sample_rate=int(msg.get("sample_rate", 16000)),
                audio_mode=str(msg.get("audio_mode", "call")),
                source_language=str(msg.get("source_language", "auto")),
                target_language=str(msg.get("target_language", "English")),
                translate=bool(msg.get("translate", True)),
                keywords=list(msg.get("keywords") or []),
            )
        elif "bytes" in first and first["bytes"]:
            initial_audio = first["bytes"]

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
        )
        runtime.active_sessions[session_id] = pipeline

        llm_ok, llm_model = await runtime.translator.health()
        gpu = await asyncio.to_thread(query_gpu_stats)
        await send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "stt_model": runtime.cfg.whisper_model,
                "llm_model": llm_model if llm_ok else "unavailable",
                "gpu": gpu.get("name", "GPU"),
                "known_speakers": len(runtime.speakers.list_profiles()),
            }
        )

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
