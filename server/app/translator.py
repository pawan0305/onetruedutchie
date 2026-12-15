"""Local GPU LLM client (on-demand managed llama-server) for context-aware live translation."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import List, Optional, Tuple

import httpx

from .config import ServerConfig
from .gpu_manager import ManagedLlamaServer

logger = logging.getLogger("dutchie.translator")

LANG_NAME_TO_CODE = {
    "english": "en",
    "dutch": "nl",
    "flemish": "nl",
    "german": "de",
    "french": "fr",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "polish": "pl",
    "russian": "ru",
    "ukrainian": "uk",
    "turkish": "tr",
    "arabic": "ar",
    "hindi": "hi",
    "chinese": "zh",
    "chinese (simplified)": "zh",
    "chinese (traditional)": "zh",
    "japanese": "ja",
    "korean": "ko",
    "indonesian": "id",
    "vietnamese": "vi",
    "thai": "th",
}

THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def languages_match(detected_code: Optional[str], target_language: str) -> bool:
    if not detected_code:
        return False
    det = detected_code.strip().lower().split("-", 1)[0]
    tgt_low = target_language.strip().lower()
    tgt_code = LANG_NAME_TO_CODE.get(tgt_low, tgt_low[:2])
    return det == tgt_code


class LocalTranslator:
    """Fast, context-aware local GPU translator that wakes llama-server strictly on demand."""

    def __init__(self, cfg: ServerConfig, llama: ManagedLlamaServer):
        self.cfg = cfg
        self.llama = llama
        self.base_url = cfg.llm_base_url.rstrip("/")
        self._sem = asyncio.Semaphore(max(1, cfg.llm_concurrency))
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=10.0, read=25.0, write=15.0, pool=20.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> Tuple[bool, str]:
        """Non-waking status check."""
        return await self.llama.status()

    async def translate_segment(
        self,
        text: str,
        target_language: str,
        detected_language: Optional[str],
        context_lines: List[str],
        speaker: Optional[str] = None,
    ) -> Tuple[str, int]:
        cleaned = text.strip()
        if not cleaned:
            return "", 0
        if languages_match(detected_language, target_language):
            return cleaned, 0

        await self.llama.ensure_running()

        system_prompt = (
            f"You are a live meeting interpreter translating spoken utterances into natural, idiomatic {target_language}.\n"
            f"Rules:\n"
            f"- Translate ONLY the final utterance marked [TRANSLATE]. Use [CONTEXT] purely to resolve pronouns, jargon, and tone — NEVER include or repeat [CONTEXT] in your output.\n"
            f"- Output ONLY the {target_language} translation. No labels, no quotes, no speaker name, no explanations.\n"
            f"- If already in {target_language}, return it cleanly with fixed punctuation.\n"
            f"- Keep names, numbers, dates, and technical acronyms intact.\n"
            f"- For mixed-language speech (e.g. Dutch with English tech terms), produce smooth natural {target_language}."
        )

        if context_lines:
            ctx_block = "\n".join(context_lines[-3:])
            spk_prefix = f"{speaker}: " if speaker else ""
            user_prompt = f"[CONTEXT]\n{ctx_block}\n\n[TRANSLATE]\n{spk_prefix}{cleaned}"
        else:
            user_prompt = f"[TRANSLATE]\n{cleaned}"

        payload = {
            "model": self.cfg.llm_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.15,
            "max_tokens": 384,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        t0 = time.perf_counter()
        data = None
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                async with self._sem:
                    self.llama.touch()
                    resp = await self._client.post("/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    self.llama.touch()
                break
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                retryable = status is None or status >= 500
                if attempt == 0 and retryable:
                    logger.warning(
                        "Local LLM translation failed (%s: %s); auto-restarting llama-server and retrying once",
                        type(exc).__name__,
                        exc,
                    )
                    await self.llama.restart(reason=f"{type(exc).__name__}")
                    continue
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        if data is None:
            raise RuntimeError(f"LLM translation failed: {last_exc!r}")

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        choices = data.get("choices") or []
        out = ""
        if choices:
            out = (choices[0].get("message", {}).get("content") or "").strip()
        out = THINK_TAG_RE.sub("", out).strip()
        for prefix in ("[TRANSLATE]", "Translation:"):
            if out.startswith(prefix):
                out = out[len(prefix) :].strip()
        if speaker and out.startswith(f"{speaker}:"):
            out = out[len(speaker) + 1 :].strip()
        if len(out) >= 2 and out[0] == '"' and out[-1] == '"':
            out = out[1:-1].strip()
        return out or cleaned, elapsed_ms
