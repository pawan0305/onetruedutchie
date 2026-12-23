"""On-demand GPU process manager for local llama-server (0 MiB VRAM when idle).

Supports dynamic `n_gpu_layers` matched to the active STT preset's VRAM budget so
`parakeet-v3` (0 MiB STT) gets full GPU LLM offload while `whisper-turbo` /
`whisper-large-v3` stay safely within 4 GB VRAM with zero CUDA OOMs.
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import os
import signal
import subprocess
import threading
import time
from typing import Callable, Deque, Optional, Tuple

import httpx

from .config import ServerConfig

logger = logging.getLogger("dutchie.gpu")


def build_llama_cmd(
    cfg: ServerConfig,
    *,
    ngl: int,
    kv_type: str,
    with_spec: bool,
) -> list[str]:
    """Build llama-server argv; guard ngram-mod strictly to full-GPU offload (ngl >= 32)."""
    base = [
        cfg.llm_bin,
        "--model", str(cfg.llm_model_path),
        "--alias", cfg.llm_model_name,
        "--host", "127.0.0.1",
        "--port", str(cfg.llm_port),
        "--n-gpu-layers", str(ngl),
        "--ctx-size", str(cfg.llm_ctx_size),
        "--parallel", str(cfg.llm_parallel),
        "--kv-unified",
        "--flash-attn", "on",
        "--cache-type-k", kv_type,
        "--cache-type-v", kv_type,
        "--cache-reuse", str(max(0, cfg.llm_cache_reuse)),
        "--threads", str(cfg.llm_threads),
    ]
    if with_spec and ngl >= 32 and cfg.llm_spec_type.lower() == "ngram-mod":
        base.extend([
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", str(cfg.llm_spec_ngram_match),
            "--spec-ngram-mod-n-min", str(cfg.llm_spec_ngram_min),
            "--spec-ngram-mod-n-max", str(cfg.llm_spec_ngram_max),
        ])
    return base


class ManagedLlamaServer:
    """Spawns llama-server on GPU only when needed and terminates it when idle (0 MiB VRAM)."""

    def __init__(
        self,
        cfg: ServerConfig,
        get_gpu_layers: Optional[Callable[[], int]] = None,
    ):
        self.cfg = cfg
        self._get_gpu_layers = get_gpu_layers
        self._proc: Optional[subprocess.Popen] = None
        self._lock = asyncio.Lock()
        self._last_used: float = 0.0
        self._starting = False
        self._ready = False
        self._active_ngl: Optional[int] = None
        self._spec_supported: bool = bool(cfg.llm_spec_type and cfg.llm_spec_type.lower() != "none")
        self._stderr_tail: Deque[str] = deque(maxlen=80)
        self._stderr_thread: Optional[threading.Thread] = None

    def _start_stderr_drain(self, pipe) -> None:
        """Continuously drain llama-server stderr in a daemon thread so the 64 KiB
        Linux pipe buffer NEVER fills up and deadlocks llama-server mid-meeting!"""
        self._stderr_tail.clear()

        def _drain() -> None:
            try:
                for raw in iter(pipe.readline, b""):
                    line = raw.decode("utf-8", "ignore").rstrip()
                    if line:
                        self._stderr_tail.append(line)
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        t = threading.Thread(target=_drain, name="llama-stderr-drain", daemon=True)
        t.start()
        self._stderr_thread = t

    def recent_stderr(self, max_chars: int = 600) -> str:
        joined = "\n".join(self._stderr_tail)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def is_ready(self) -> bool:
        return self._ready and self.is_running

    @property
    def active_ngl(self) -> Optional[int]:
        return self._active_ngl if self.is_running else None

    @property
    def last_used(self) -> float:
        return self._last_used

    def touch(self) -> None:
        self._last_used = time.monotonic()

    def target_gpu_layers(self) -> int:
        if self._get_gpu_layers is not None:
            try:
                return max(0, int(self._get_gpu_layers()))
            except Exception:
                pass
        return self.cfg.llm_gpu_layers

    async def ensure_vram_budget(self, target_ngl: int) -> bool:
        """Stop running llama-server if its current GPU layer count exceeds the budget
        for a newly selected STT model, OR is far below a newly freed budget (e.g. switching
        from Whisper Large-v3 ngl=10 to Parakeet CPU ngl=36)."""
        async with self._lock:
            if not self.is_running:
                return False
            if self._active_ngl is not None and (
                self._active_ngl > target_ngl or (target_ngl - self._active_ngl) >= 12
            ):
                logger.info(
                    "Stopping local GPU LLM (ngl=%d -> target=%d) to match STT preset VRAM budget",
                    self._active_ngl,
                    target_ngl,
                )
                await self._kill_proc_locked()
                return True
            return False

    async def ensure_running(self, override_ngl: Optional[int] = None) -> None:
        """Start llama-server if not already healthy; takes ~1.5-2.5s from SSD cache.

        When `override_ngl` is provided (e.g. post-call polish with STT unloaded -> 36 layers),
        restarts with full GPU offload and upgrades KV cache to q8_0 when headroom allows.
        """
        self.touch()
        desired_ngl = max(0, int(override_ngl)) if override_ngl is not None else self.target_gpu_layers()
        if self.is_ready and (override_ngl is None or self._active_ngl == desired_ngl):
            return
        async with self._lock:
            self.touch()
            if self.is_ready and (override_ngl is None or self._active_ngl == desired_ngl):
                return
            if self.is_running:
                await self._kill_proc_locked()
            model_path = self.cfg.llm_model_path
            if not model_path.exists():
                raise RuntimeError(f"LLM GGUF model missing at {model_path}")
            if not os.path.exists(self.cfg.llm_bin):
                raise RuntimeError(f"llama-server binary missing at {self.cfg.llm_bin}")

            ngl = desired_ngl
            # Upgrade KV cache precision to q8_0 when GPU has full headroom (Parakeet CPU / standalone polish),
            # keeping q4_0 when co-resident with CUDA Whisper inside 4 GB VRAM.
            kv_type = "q8_0" if ngl >= 32 else "q4_0"

            def _build_cmd(with_spec: bool) -> list[str]:
                return build_llama_cmd(self.cfg, ngl=ngl, kv_type=kv_type, with_spec=with_spec)

            env = os.environ.copy()
            llama_dir = os.path.dirname(self.cfg.llm_bin)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{llama_dir}:{prev_ld}" if prev_ld else llama_dir

            # Only enable ngram-mod speculative decoding when GPU offload is full (ngl >= 32).
            # On partial CPU/GPU splits (e.g. ngl=24 co-resident with Whisper Turbo), verifying 64 drafted
            # tokens across 12 CPU layers pegs CPU at ~460% and triggers thermal throttling (87C / 6.5 t/s).
            spec_eligible = self._spec_supported and ngl >= 32
            for attempt in range(2):
                use_spec = spec_eligible and attempt == 0
                cmd = _build_cmd(use_spec)
                spec_label = "ngram-mod" if use_spec else ("off(ngl<32)" if (self._spec_supported and ngl < 32) else "off")
                logger.info(
                    "Waking local GPU LLM (%s, ngl=%d, ctx=%d, kv=%s, spec=%s)...",
                    self.cfg.llm_model_name,
                    ngl,
                    self.cfg.llm_ctx_size,
                    kv_type,
                    spec_label,
                )
                t0 = time.perf_counter()
                self._starting = True
                self._active_ngl = ngl
                try:
                    self._proc = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        start_new_session=True,
                    )
                    if self._proc.stderr is not None:
                        self._start_stderr_drain(self._proc.stderr)
                    health_url = f"http://127.0.0.1:{self.cfg.llm_port}/health"
                    async with httpx.AsyncClient(timeout=2.0) as client:
                        deadline = time.monotonic() + 45.0
                        while time.monotonic() < deadline:
                            if self._proc.poll() is not None:
                                await asyncio.sleep(0.05)
                                err_tail = self.recent_stderr(600)
                                self._proc = None
                                self._active_ngl = None
                                # Auto-fallback cleanly if container's llama-server doesn't support --spec-type ngram-mod.
                                if use_spec and ("invalid argument" in err_tail.lower() or "unknown" in err_tail.lower() or "spec" in err_tail.lower()):
                                    logger.warning("llama-server rejected ngram-mod flags; retrying without speculative decoding")
                                    self._spec_supported = False
                                    break
                                raise RuntimeError(f"llama-server exited early: {err_tail}")
                            try:
                                r = await client.get(health_url)
                                if r.status_code == 200:
                                    self._ready = True
                                    logger.info(
                                        "Local GPU LLM awake in %.2fs (ngl=%d, kv=%s, spec=%s)",
                                        time.perf_counter() - t0,
                                        ngl,
                                        kv_type,
                                        "ngram-mod" if use_spec else "off",
                                    )
                                    self.touch()
                                    return
                            except Exception:
                                pass
                            await asyncio.sleep(0.15)
                        else:
                            await self._kill_proc_locked()
                            raise RuntimeError("Timed out waiting for llama-server to wake")
                finally:
                    self._starting = False

    async def _kill_proc_locked(self) -> None:
        self._ready = False
        self._active_ngl = None
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        for _ in range(25):
            if proc.poll() is not None:
                break
            await asyncio.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=3)
        if proc.stderr:
            try:
                proc.stderr.close()
            except Exception:
                pass

    async def stop(self) -> bool:
        """Terminate llama-server so the OS reclaims 100% of its GPU VRAM."""
        async with self._lock:
            if not self.is_running:
                return False
            logger.info("Unloading local GPU LLM (idle sleep -> 0 MiB VRAM)")
            await self._kill_proc_locked()
            return True

    async def restart(self, reason: str = "recovery") -> None:
        """Force-kill a hung or crashed llama-server and cleanly respawn it."""
        async with self._lock:
            if self.is_running:
                logger.warning(
                    "Restarting local GPU LLM (%s). Recent stderr: %s",
                    reason,
                    self.recent_stderr(300) or "<empty>",
                )
                await self._kill_proc_locked()
        await self.ensure_running()

    async def status(self) -> Tuple[bool, str]:
        """Non-waking status probe (does NOT load the GPU!)."""
        if self.is_ready:
            return True, self.cfg.llm_model_name
        if self.is_running:
            return False, f"{self.cfg.llm_model_name} (waking)"
        return False, f"{self.cfg.llm_model_name} (sleeping)"
