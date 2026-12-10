"""On-demand GPU process manager for local llama-server (0 MiB VRAM when idle).

Supports dynamic `n_gpu_layers` matched to the active STT preset's VRAM budget so
`parakeet-v3` (0 MiB STT) gets full GPU LLM offload while `whisper-turbo` /
`whisper-large-v3` stay safely within 4 GB VRAM with zero CUDA OOMs.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
from typing import Callable, Optional, Tuple

import httpx

from .config import ServerConfig

logger = logging.getLogger("dutchie.gpu")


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

    async def ensure_running(self) -> None:
        """Start llama-server if not already healthy; takes ~1.5-2.5s from SSD cache."""
        self.touch()
        if self.is_ready:
            return
        async with self._lock:
            self.touch()
            if self.is_ready:
                return
            if self.is_running:
                await self._kill_proc_locked()
            model_path = self.cfg.llm_model_path
            if not model_path.exists():
                raise RuntimeError(f"LLM GGUF model missing at {model_path}")
            if not os.path.exists(self.cfg.llm_bin):
                raise RuntimeError(f"llama-server binary missing at {self.cfg.llm_bin}")

            ngl = self.target_gpu_layers()
            cmd = [
                self.cfg.llm_bin,
                "--model", str(model_path),
                "--alias", self.cfg.llm_model_name,
                "--host", "127.0.0.1",
                "--port", str(self.cfg.llm_port),
                "--n-gpu-layers", str(ngl),
                "--ctx-size", str(self.cfg.llm_ctx_size),
                "--parallel", str(self.cfg.llm_parallel),
                "--kv-unified",
                "--flash-attn", "on",
                "--cache-type-k", "q4_0",
                "--cache-type-v", "q4_0",
                "--cache-reuse", "256",
                "--threads", str(self.cfg.llm_threads),
            ]
            env = os.environ.copy()
            llama_dir = os.path.dirname(self.cfg.llm_bin)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{llama_dir}:{prev_ld}" if prev_ld else llama_dir

            logger.info(
                "Waking local GPU LLM (%s, ngl=%d, ctx=%d)...",
                self.cfg.llm_model_name,
                ngl,
                self.cfg.llm_ctx_size,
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
                health_url = f"http://127.0.0.1:{self.cfg.llm_port}/health"
                async with httpx.AsyncClient(timeout=2.0) as client:
                    deadline = time.monotonic() + 45.0
                    while time.monotonic() < deadline:
                        if self._proc.poll() is not None:
                            err_tail = ""
                            if self._proc.stderr:
                                err_tail = self._proc.stderr.read().decode("utf-8", "ignore")[-600:]
                            self._proc = None
                            self._active_ngl = None
                            raise RuntimeError(f"llama-server exited early: {err_tail}")
                        try:
                            r = await client.get(health_url)
                            if r.status_code == 200:
                                self._ready = True
                                logger.info(
                                    "Local GPU LLM awake in %.2fs (ngl=%d)",
                                    time.perf_counter() - t0,
                                    ngl,
                                )
                                self.touch()
                                return
                        except Exception:
                            pass
                        await asyncio.sleep(0.15)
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

    async def status(self) -> Tuple[bool, str]:
        """Non-waking status probe (does NOT load the GPU!)."""
        if self.is_ready:
            return True, self.cfg.llm_model_name
        if self.is_running:
            return False, f"{self.cfg.llm_model_name} (waking)"
        return False, f"{self.cfg.llm_model_name} (sleeping)"
