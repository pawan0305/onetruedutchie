"""4-tier priority router for local llama-server (P0 rescue > P1 translate > P2 repair > P3 pulse).

On RTX 3050 4 GB with `--parallel 2`:
  - `P0` (`live/rescue`): Slot 0 pinned, dedicated interactive rescue; cancels P2/P3 immediately.
  - `P1` (`translate_segment`): Uses ANY free slot (`id_slot=None`, concurrency `cfg.llm_concurrency`)
    so fast back-to-back sentences never serialize behind repair or one stuck slot; cancels P2/P3.
  - `P2` (`live/repair`): Tier-A background repair — yields immediately (LlmBusyError) if any P0/P1
    is active or queued, and aborts if P0/P1 arrives mid-flight.
  - `P3` (`live/pulse`): Lazy background digest — yields immediately (HTTP 429) if P0/P1/P2 is busy.

ReadTimeout NEVER kills/restarts llama-server (only genuine connection/process death restarts it),
preventing cascading restart death spirals during bursty or thermally throttled calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import httpx

from .config import ServerConfig, filter_glossary_terms
from .gpu_manager import ManagedLlamaServer

logger = logging.getLogger("dutchie.llm_router")

THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL)
ALIAS_RE = re.compile(r"^S\d+$")


class LlmBusyError(RuntimeError):
    """Raised when P2 background work yields to active P0/P1 traffic."""


def strip_think_and_fences(raw: str) -> str:
    text = THINK_TAG_RE.sub("", str(raw or ""))
    text = UNCLOSED_THINK_RE.sub("", text).strip()
    if text.startswith("```"):
        nl = text.find("\n")
        body = text[nl + 1 :] if nl != -1 else text[3:]
        body = body.strip()
        if body.endswith("```"):
            body = body[:-3].strip()
        return body
    return text


def extract_json_object(raw: str) -> Optional[dict]:
    cleaned = strip_think_and_fences(raw)
    candidates: List[str] = []
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.append(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def format_aliased_segments(
    segments: Sequence[dict],
    max_segments: int = 80,
    max_chars: int = 12_000,
) -> Tuple[str, Set[str], List[str]]:
    """Format segments with compact `[S##]` aliases (most recent tail if over budget)."""
    valid_aliases: Set[str] = set()
    ordered_aliases: List[str] = []
    lines: List[str] = []

    selected = list(segments[-max_segments:]) if max_segments > 0 else list(segments)
    for idx, seg in enumerate(selected, start=1):
        raw_alias = str(seg.get("alias") or "").strip().upper()
        alias = raw_alias if ALIAS_RE.match(raw_alias) else f"S{idx}"
        speaker = str(seg.get("speaker") or ("You" if seg.get("is_self") else "Speaker")).strip()
        text = str(seg.get("text") or "").strip()
        english = str(seg.get("english") or "").strip()
        if not text and not english:
            continue
        display = english if (english and english.lower() != text.lower()) else text
        if english and text and english.lower() != text.lower():
            line = f"[{alias}] {speaker}: {display} (orig: {text})"
        else:
            line = f"[{alias}] {speaker}: {display}"
        lines.append(line)
        valid_aliases.add(alias)
        ordered_aliases.append(alias)

    # Trim oldest lines if character budget exceeded while keeping alias set exact.
    total = sum(len(ln) + 1 for ln in lines)
    while lines and total > max_chars and len(lines) > 1:
        dropped = lines.pop(0)
        dropped_alias = ordered_aliases.pop(0)
        valid_aliases.discard(dropped_alias)
        total -= len(dropped) + 1

    return "\n".join(lines), valid_aliases, ordered_aliases


def filter_valid_aliases(raw_aliases: Any, valid_aliases: Set[str], limit: int = 12) -> List[str]:
    if not isinstance(raw_aliases, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_aliases:
        s = str(item or "").strip().strip("[]").upper()
        if s in valid_aliases and s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


class LlmPriorityRouter:
    """Slot-pinned P0/P1/P2 async client in front of ManagedLlamaServer."""

    def __init__(self, cfg: ServerConfig, llama: ManagedLlamaServer):
        self.cfg = cfg
        self.llama = llama
        self.base_url = cfg.llm_base_url.rstrip("/")
        self._p0_sem = asyncio.Semaphore(1)  # Slot 0: interactive rescue
        # P1 translation uses all available parallel slots when no P0 is active!
        self._p1_sem = asyncio.Semaphore(max(1, cfg.llm_concurrency))
        self._p0_active = 0
        self._p1_active = 0
        self._p2_active = 0
        self._p3_active = 0
        self._bg_cancel_event = asyncio.Event()
        self._supports_id_slot = cfg.llm_parallel >= 2
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=20.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    async def close(self) -> None:
        await self._client.aclose()

    def has_high_priority_active(self) -> bool:
        return self._p0_active > 0 or self._p1_active > 0

    def _cancel_bg_if_running(self) -> None:
        if self._p2_active > 0 or self._p3_active > 0:
            self._bg_cancel_event.set()

    async def complete(
        self,
        *,
        priority: int,
        messages: List[Dict[str, str]],
        max_tokens: int = 384,
        temperature: float = 0.15,
        json_mode: bool = False,
        json_schema: Optional[dict] = None,
        timeout_s: float = 45.0,
        ensure_running: bool = True,
    ) -> Tuple[str, int]:
        """Execute a chat completion with strict 4-tier arbitration: P0 > P1 > P2 > P3."""
        if priority >= 3:
            if self._p0_active > 0 or self._p1_active > 0 or self._p2_active > 0 or self._p3_active > 0:
                raise LlmBusyError("llm_busy_higher_priority")
            self._bg_cancel_event.clear()
            self._p3_active += 1
            try:
                if ensure_running:
                    await self.llama.ensure_running()
                if self._p0_active > 0 or self._p1_active > 0 or self._p2_active > 0 or self._bg_cancel_event.is_set():
                    raise LlmBusyError("llm_preempted_by_higher_priority")
                return await self._post_cancellable_bg(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                    json_schema=json_schema,
                    id_slot=None,
                    timeout_s=timeout_s,
                    tier=3,
                )
            finally:
                self._p3_active -= 1

        if priority == 2:
            if self._p0_active > 0 or self._p1_active > 0 or self._p2_active > 0:
                raise LlmBusyError("llm_busy_higher_priority")
            self._bg_cancel_event.clear()
            self._p2_active += 1
            try:
                if ensure_running:
                    await self.llama.ensure_running()
                if self._p0_active > 0 or self._p1_active > 0 or self._bg_cancel_event.is_set():
                    raise LlmBusyError("llm_preempted_by_higher_priority")
                return await self._post_cancellable_bg(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                    json_schema=json_schema,
                    id_slot=None,
                    timeout_s=timeout_s,
                    tier=2,
                )
            finally:
                self._p2_active -= 1

        if priority == 0:
            self._p0_active += 1
            self._cancel_bg_if_running()
            try:
                async with self._p0_sem:
                    if ensure_running:
                        await self.llama.ensure_running()
                    slot = 0 if self._supports_id_slot else None
                    return await self._post_with_retry(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        json_mode=json_mode,
                        json_schema=json_schema,
                        id_slot=slot,
                        timeout_s=timeout_s,
                    )
            finally:
                self._p0_active -= 1

        # P1: Live Translation — allowed on ANY free slot (id_slot=None), cancels background P2/P3!
        self._p1_active += 1
        self._cancel_bg_if_running()
        try:
            async with self._p1_sem:
                if ensure_running:
                    await self.llama.ensure_running()
                return await self._post_with_retry(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                    json_schema=json_schema,
                    id_slot=None,
                    timeout_s=timeout_s,
                )
        finally:
            self._p1_active -= 1

    def _build_payload(
        self,
        *,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        json_schema: Optional[dict],
        id_slot: Optional[int],
    ) -> dict:
        payload: dict = {
            "model": self.cfg.llm_model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if id_slot is not None and self._supports_id_slot:
            payload["id_slot"] = id_slot
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema},
            }
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    async def _post_cancellable_bg(
        self,
        *,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        json_schema: Optional[dict],
        id_slot: Optional[int],
        timeout_s: float,
        tier: int,
    ) -> Tuple[str, int]:
        t0 = time.perf_counter()
        payload = self._build_payload(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
            json_schema=json_schema,
            id_slot=id_slot,
        )
        req_task = asyncio.create_task(
            self._client.post("/chat/completions", json=payload, timeout=timeout_s)
        )
        cancel_task = asyncio.create_task(self._bg_cancel_event.wait())
        done, pending = await asyncio.wait(
            {req_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()
        if cancel_task in done and req_task not in done:
            # Suppress unhandled CancelledError noise on cancelled background request.
            try:
                await req_task
            except (asyncio.CancelledError, Exception):
                pass
            raise LlmBusyError(f"llm_preempted_p{tier}")
        resp = req_task.result()
        if resp.status_code == 400 and ("id_slot" in payload or "response_format" in payload):
            payload.pop("id_slot", None)
            if "json_schema" in str(payload.get("response_format", "")):
                payload["response_format"] = {"type": "json_object"}
            resp = await self._client.post("/chat/completions", json=payload, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        self.llama.touch()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _extract_content(data), elapsed_ms

    async def _post_with_retry(
        self,
        *,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        json_schema: Optional[dict],
        id_slot: Optional[int],
        timeout_s: float,
    ) -> Tuple[str, int]:
        t0 = time.perf_counter()
        payload = self._build_payload(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
            json_schema=json_schema,
            id_slot=id_slot,
        )
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                self.llama.touch()
                resp = await self._client.post("/chat/completions", json=payload, timeout=timeout_s)
                if resp.status_code == 400 and attempt == 0:
                    changed = False
                    if "id_slot" in payload:
                        self._supports_id_slot = False
                        payload.pop("id_slot", None)
                        changed = True
                    if json_schema is not None and payload.get("response_format", {}).get("type") == "json_schema":
                        payload["response_format"] = {"type": "json_object"}
                        changed = True
                    if changed:
                        continue
                resp.raise_for_status()
                data = resp.json()
                self.llama.touch()
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return _extract_content(data), elapsed_ms
            except httpx.TimeoutException as exc:
                # NEVER kill/restart llama-server on ReadTimeout — restarting wipes all other
                # live in-flight translations and causes cascading timeout death spirals!
                logger.warning("Local LLM request timed out (%s, %.1fs); NOT restarting llama-server", type(exc).__name__, timeout_s)
                raise RuntimeError(f"llm_timeout: {type(exc).__name__}") from exc
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                proc_dead = not getattr(self.llama, "is_running", True)
                is_conn_death = isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)) or proc_dead
                is_server_5xx = status is not None and status >= 500 and status != 503
                if attempt == 0 and (is_conn_death or is_server_5xx):
                    logger.warning(
                        "Local LLM connection/process failure (%s); restarting llama-server once",
                        type(exc).__name__ if status is None else f"HTTP {status}",
                    )
                    await self.llama.restart(reason=type(exc).__name__ if status is None else f"HTTP {status}")
                    continue
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        raise RuntimeError(f"LLM request failed: {last_exc!r}")

    async def live_pulse(
        self,
        *,
        segments: Sequence[dict],
        target_language: str,
        prev_topic: Optional[str] = None,
        glossary_terms: Optional[Sequence[str]] = None,
    ) -> dict:
        """P2 abortable rolling 2-3 line live pulse (matches real 63% catch-up/clarify demand)."""
        transcript, valid_aliases, ordered_aliases = format_aliased_segments(
            segments, max_segments=40, max_chars=5500
        )
        if not transcript:
            return {
                "now_topic": prev_topic or "Waiting for speech",
                "rolling_2m_digest": "",
                "open_question_for_me": None,
                "idiom_notes": [],
                "cited_aliases": [],
                "model": self.cfg.llm_model_name,
                "latency_ms": 0,
            }

        glossary = filter_glossary_terms(glossary_terms or [], max_terms=24)
        glossary_block = f"\nKnown terms: {', '.join(glossary)}." if glossary else ""
        prev_line = f"\nPrevious topic: {prev_topic.strip()[:80]}" if prev_topic else ""
        alias_hint = f"Valid aliases: {', '.join(ordered_aliases[-24:])}."

        system_prompt = (
            f"You are an ultra-concise live meeting pulse assistant writing in {target_language}.\n"
            f"Output ONLY raw JSON matching:\n"
            f'{{"now_topic":"<=6 words","rolling_2m_digest":"1-2 crisp sentences","open_question_for_me":"question or null","idiom_notes":[{{"term":"phrase","explanation":"<=12 words","seg_alias":"S1"}}],"cited_aliases":["S1"]}}\n'
            f"Rules:\n"
            f"- Summarize ONLY what is explicitly in the transcript.\n"
            f"- `open_question_for_me`: non-null ONLY if someone directly asked You/the user a question or requested input.\n"
            f"- `idiom_notes`: 0-3 tricky Dutch idioms, jargon, or acronyms explained simply.\n"
            f"- Cite ONLY valid `[S##]` aliases present in the transcript. NEVER invent IDs."
            f"{glossary_block}"
        )
        user_prompt = f"{alias_hint}{prev_line}\n\nTranscript:\n{transcript}\n\nReturn JSON now."

        raw, latency_ms = await self.complete(
            priority=3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=280,
            temperature=0.15,
            json_mode=True,
            timeout_s=18.0,
        )
        parsed = extract_json_object(raw) or {}
        now_topic = str(parsed.get("now_topic") or prev_topic or "Live discussion").strip()[:80]
        digest = str(parsed.get("rolling_2m_digest") or "").strip()[:420]
        raw_q = parsed.get("open_question_for_me")
        open_q = str(raw_q).strip()[:240] if raw_q and str(raw_q).strip().lower() not in ("null", "none") else None

        idioms: List[dict] = []
        raw_idioms = parsed.get("idiom_notes")
        if isinstance(raw_idioms, list):
            for entry in raw_idioms[:3]:
                if not isinstance(entry, dict):
                    continue
                term = str(entry.get("term") or "").strip()[:60]
                expl = str(entry.get("explanation") or "").strip()[:140]
                sal = str(entry.get("seg_alias") or "").strip().strip("[]").upper()
                if term and expl:
                    idioms.append(
                        {
                            "term": term,
                            "explanation": expl,
                            "seg_alias": sal if sal in valid_aliases else (ordered_aliases[-1] if ordered_aliases else ""),
                        }
                    )

        cited = filter_valid_aliases(parsed.get("cited_aliases"), valid_aliases, limit=6)
        return {
            "now_topic": now_topic,
            "rolling_2m_digest": digest,
            "open_question_for_me": open_q,
            "idiom_notes": idioms,
            "cited_aliases": cited,
            "model": self.cfg.llm_model_name,
            "latency_ms": latency_ms,
        }

    async def live_rescue(
        self,
        *,
        mode: str,
        segments: Sequence[dict],
        target_language: str,
        question: Optional[str] = None,
        history: Optional[Sequence[dict]] = None,
        glossary_terms: Optional[Sequence[str]] = None,
    ) -> dict:
        """P0 Slot-0 pinned rescue call (`catch_up` | `explain_last` | `draft_reply` | `ask`)."""
        norm_mode = mode.strip().lower()
        if norm_mode not in ("catch_up", "explain_last", "draft_reply", "ask"):
            norm_mode = "ask"

        transcript, valid_aliases, ordered_aliases = format_aliased_segments(
            segments, max_segments=80, max_chars=9000
        )
        if not transcript:
            return {
                "answer": "No transcript captured yet.",
                "cited_aliases": [],
                "source_alias": None,
                "mode": norm_mode,
                "model": self.cfg.llm_model_name,
                "latency_ms": 0,
            }

        glossary = filter_glossary_terms(glossary_terms or [], max_terms=24)
        glossary_block = f"\nKnown terms: {', '.join(glossary)}." if glossary else ""
        task_map = {
            "catch_up": "Give a crisp 2-3 sentence catch-up covering what was discussed most recently and anything directed at You.",
            "explain_last": "Translate and plainly explain the last utterance (especially any Dutch idiom, nuance, or implied ask) in 1-2 sentences.",
            "draft_reply": "Draft ONE natural, concise spoken reply the user can say out loud right now, grounded strictly in the last 90 seconds. Include no preamble.",
            "ask": f"Answer the user's question plainly in 1-2 sentences (longer only if explicitly asked): {question or ''}",
        }
        system_prompt = (
            f"You are a fast, grounded live meeting rescue assistant responding in {target_language}.\n"
            f"Output ONLY raw JSON matching:\n"
            f'{{"answer":"concise plain-text answer","cited_aliases":["S1"],"source_alias":"S1"}}\n'
            f"Rules:\n"
            f"- Ground every fact strictly in the transcript. If unknown, say so plainly.\n"
            f"- Never use markdown headings or bullets inside `answer`.\n"
            f"- Cite ONLY valid `[S##]` aliases present in the transcript."
            f"{glossary_block}"
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Transcript:\n{transcript}"},
            {"role": "assistant", "content": "Understood."},
        ]
        if history:
            for item in list(history)[-6:]:
                role = str(item.get("role") or "user")
                if role not in ("user", "assistant"):
                    continue
                content = str(item.get("content") or "").strip()[:1200]
                if content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": task_map[norm_mode]})

        raw, latency_ms = await self.complete(
            priority=0,
            messages=messages,
            max_tokens=320,
            temperature=0.2,
            json_mode=True,
            timeout_s=25.0,
        )
        parsed = extract_json_object(raw)
        if parsed and str(parsed.get("answer") or "").strip():
            answer = str(parsed["answer"]).strip()
            cited = filter_valid_aliases(parsed.get("cited_aliases"), valid_aliases, limit=8)
            raw_src = str(parsed.get("source_alias") or "").strip().strip("[]").upper()
            source_alias = raw_src if raw_src in valid_aliases else (cited[0] if cited else (ordered_aliases[-1] if ordered_aliases else None))
        else:
            answer = strip_think_and_fences(raw).strip()
            cited = [ordered_aliases[-1]] if ordered_aliases else []
            source_alias = ordered_aliases[-1] if ordered_aliases else None

        return {
            "answer": answer,
            "cited_aliases": cited,
            "source_alias": source_alias,
            "mode": norm_mode,
            "model": self.cfg.llm_model_name,
            "latency_ms": latency_ms,
        }

    async def generate_beats(
        self,
        *,
        segments: Sequence[dict],
        target_language: str,
        glossary_terms: Optional[Sequence[str]] = None,
    ) -> List[dict]:
        """Generate 5-7 post-call chapter beats with grounded `[S##]` citations."""
        if not segments:
            return []
        transcript, valid_aliases, ordered_aliases = format_aliased_segments(
            segments, max_segments=180, max_chars=18_000
        )
        alias_to_start: Dict[str, int] = {}
        for idx, seg in enumerate(segments[-180:], start=1):
            raw_alias = str(seg.get("alias") or "").strip().upper()
            alias = raw_alias if ALIAS_RE.match(raw_alias) else f"S{idx}"
            alias_to_start[alias] = int(seg.get("start_ms") or seg.get("offset_ms") or 0)

        glossary = filter_glossary_terms(glossary_terms or [], max_terms=24)
        glossary_block = f"\nKnown terms: {', '.join(glossary)}." if glossary else ""
        system_prompt = (
            f"You organize a meeting transcript into 3 to 7 chronological chapter beats in {target_language}.\n"
            f"Output ONLY raw JSON matching:\n"
            f'{{"beats":[{{"title":"3-6 word topic","summary":"1-2 factual sentences","start_ms":0,"cited_aliases":["S1"]}}]}}\n'
            f"Rules:\n"
            f"- Chronological order covering the full conversation.\n"
            f"- Cite ONLY valid `[S##]` aliases present in the transcript. NEVER invent facts."
            f"{glossary_block}"
        )
        raw, _latency_ms = await self.complete(
            priority=1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Transcript:\n{transcript}\n\nReturn JSON beats now."},
            ],
            max_tokens=900,
            temperature=0.2,
            json_mode=True,
            timeout_s=60.0,
        )
        parsed = extract_json_object(raw) or {}
        raw_beats = parsed.get("beats")
        beats: List[dict] = []
        if isinstance(raw_beats, list):
            for entry in raw_beats[:7]:
                if not isinstance(entry, dict):
                    continue
                title = str(entry.get("title") or "").strip()[:90]
                summary = str(entry.get("summary") or "").strip()[:480]
                cited = filter_valid_aliases(entry.get("cited_aliases"), valid_aliases, limit=6)
                if not cited and ordered_aliases:
                    cited = [ordered_aliases[min(len(ordered_aliases) - 1, len(beats) * max(1, len(ordered_aliases) // 6))]]
                start_ms = int(entry.get("start_ms") or 0)
                if cited and cited[0] in alias_to_start:
                    start_ms = alias_to_start[cited[0]]
                if title and summary:
                    beats.append(
                        {
                            "title": title,
                            "summary": summary,
                            "start_ms": max(0, start_ms),
                            "cited_aliases": cited,
                        }
                    )
        beats.sort(key=lambda b: b["start_ms"])
        return beats


def _extract_content(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content") or "")
