"""Confidence-gated, zero-hallucination live transcript repair pipeline (v2.1.0).

4-Stage Architecture:
  Stage 0: Consumes per-word confidences (`whisper_dtw` / `tdt_logprob`) + `avg_logprob`.
  Stage 1: Deterministic suspect-span gate (<1 ms CPU, 0 LLM tokens) — catches low-prob words,
           low `avg_logprob` segments, AND overconfident fuzzy near-misses against Pre-Call
           Context Pack / glossary / attendee terms (~80% of clean finals bypass at 0 ms!).
  Stage 2: Fast deterministic edit-distance-1 entity fix (0 LLM tokens!) OR Tier-A `P1` local
           exact-span JSON patch via LlmPriorityRouter (`needs_agent_lookup` flag when ambiguous).
  Stage 3: Hard zero-hallucination validator (verbatim `from`, length fence, lexical/entity fence,
           strict number/currency/negation polarity lock).
  Stage 4: Closed-loop promotion of high-confidence context-verified fixes into live session glossary.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
import uuid
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .config import ServerConfig, filter_glossary_terms
from .llm_router import LlmBusyError, LlmPriorityRouter, extract_json_object

logger = logging.getLogger("dutchie.repair")

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'_-]*", re.UNICODE)
DIGIT_OR_CURRENCY_RE = re.compile(r"[\d€$£%]")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "een", "het", "van", "dat", "die", "met", "voor", "zijn", "ook", "nog", "wel", "maar",
    "dus", "hoe", "wat", "wie", "waar", "aan", "bij", "uit", "naar", "over", "onder",
    "okay", "yeah", "yep", "hmm", "uhm", "nou", "echt", "even", "gewoon",
})

_POLARITY_WORDS = frozenset({
    "not", "no", "never", "none", "nothing", "neither", "nor", "without", "yes", "yeah",
    "niet", "geen", "nooit", "niets", "zonder", "nee", "neen", "ja", "jawel", "wel",
})


def _levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[lb]


def _normalize_denylist(denylist: Optional[Sequence[dict]]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for item in denylist or []:
        if not isinstance(item, dict):
            continue
        f_val = str(item.get("from") or "").strip().lower()
        t_val = str(item.get("to") or "").strip().lower()
        if f_val and t_val:
            out.add((f_val, t_val))
    return out


def _normalize_context_terms(
    context_terms: Optional[Iterable[str]],
    glossary_terms: Optional[Iterable[str]],
    attendee_names: Optional[Iterable[str]] = None,
) -> List[str]:
    merged: List[str] = []
    for src in (context_terms or [], glossary_terms or [], attendee_names or []):
        for t in src:
            merged.append(str(t))
    return filter_glossary_terms(merged, max_terms=48)


def _find_fuzzy_term_hits(
    raw_text: str,
    terms: Sequence[str],
) -> List[Tuple[str, str, int, float]]:
    """Return `(surface_span, canonical_term, edit_dist, ratio)` for near-misses (never exact hits)."""
    if not raw_text or not terms:
        return []
    tokens = [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(raw_text)]
    if not tokens:
        return []

    term_lows = [(t, t.lower()) for t in terms if len(t) >= 3]
    seen_spans: Set[Tuple[str, str]] = set()
    hits: List[Tuple[str, str, int, float]] = []

    # Check unigrams and bigrams against context terms.
    for i, (tok, _s, _e) in enumerate(tokens):
        candidates = [(tok, tok.lower())]
        if i + 1 < len(tokens):
            bi = raw_text[_s : tokens[i + 1][2]]
            candidates.append((bi, bi.lower()))
        for surf, surf_low in candidates:
            if len(surf_low) < 3 or surf_low in _STOPWORDS:
                continue
            for canon, canon_low in term_lows:
                if surf_low == canon_low:
                    continue
                if abs(len(surf_low) - len(canon_low)) > 2:
                    continue
                max_d = 1 if len(canon_low) <= 5 else 2
                dist = _levenshtein(surf_low, canon_low, max_dist=max_d)
                if dist <= max_d:
                    ratio = difflib.SequenceMatcher(None, surf_low, canon_low).ratio()
                    if ratio >= 0.72 and (surf, canon) not in seen_spans:
                        seen_spans.add((surf, canon))
                        hits.append((surf, canon, dist, ratio))

    hits.sort(key=lambda h: (h[2], -h[3]))
    return hits[:8]


def detect_suspect_spans(
    raw_text: str,
    *,
    words: Optional[Sequence[dict]] = None,
    avg_logprob: Optional[float] = None,
    confidence_source: Optional[str] = None,
    context_terms: Optional[Sequence[str]] = None,
    low_prob_whisper: float = 0.55,
    low_prob_tdt: float = 0.60,
    low_avg_logprob: float = -0.55,
) -> Tuple[List[str], List[Tuple[str, str, int, float]]]:
    """Stage 1 deterministic suspect-span gate (<1 ms CPU, 0 LLM tokens)."""
    flagged: List[str] = []
    seen_flag: Set[str] = set()

    def _add(span: str) -> None:
        s = span.strip(".,!?;:\"'()[]{}")
        if s and s.lower() not in seen_flag:
            seen_flag.add(s.lower())
            flagged.append(s)

    src = (confidence_source or "").strip().lower()
    if src in ("whisper_dtw", "tdt_logprob") and words:
        thresh = low_prob_tdt if src == "tdt_logprob" else low_prob_whisper
        for w in words:
            wt = str(w.get("w") or w.get("word") or "").strip()
            clean = wt.strip(".,!?;:\"'()[]{}")
            if len(clean) < 3 or clean.lower() in _STOPWORDS:
                continue
            try:
                p = float(w.get("p") if "p" in w else w.get("probability", 1.0))
            except Exception:
                continue
            if p < thresh:
                _add(clean)

    fuzzy_hits = _find_fuzzy_term_hits(raw_text, context_terms or [])
    for surf, _canon, _dist, _ratio in fuzzy_hits:
        _add(surf)

    if avg_logprob is not None and avg_logprob < low_avg_logprob and not flagged:
        # Mark whole segment compactly (clipped) when only segment-level logprob flagged it.
        _add(raw_text[:80])

    return flagged[:12], fuzzy_hits


def _word_prob_for_span(span: str, words: Optional[Sequence[dict]]) -> Optional[float]:
    if not words or not span:
        return None
    span_low = span.strip(".,!?;:\"'()[]{}").lower()
    probs: List[float] = []
    for w in words:
        wt = str(w.get("w") or w.get("word") or "").strip(".,!?;:\"'()[]{}").lower()
        if wt and (wt == span_low or wt in span_low.split()):
            try:
                probs.append(float(w.get("p") if "p" in w else w.get("probability", 1.0)))
            except Exception:
                continue
    return min(probs) if probs else None


def validate_edit(
    raw_text: str,
    *,
    from_text: str,
    to_text: str,
    context_terms_lower: Set[str],
    denylist: Set[Tuple[str, str]],
    words: Optional[Sequence[dict]] = None,
    confidence_source: Optional[str] = None,
) -> bool:
    """Stage 3 hard zero-hallucination validator. Returns False to drop unsafe edits."""
    src = from_text.strip()
    dst = to_text.strip()
    if not src or not dst or src == dst:
        return False
    if src not in raw_text:
        return False
    if (src.lower(), dst.lower()) in denylist:
        return False

    from_words = src.split()
    to_words = dst.split()
    if len(to_words) > len(from_words) + 2:
        return False
    if len(dst) > max(len(src) * 2 + 8, 24):
        return False

    # Number / currency lock (forbid silent numeric mutation unless acoustic prob < 0.35).
    span_p = _word_prob_for_span(src, words) if confidence_source in ("whisper_dtw", "tdt_logprob") else None
    if DIGIT_OR_CURRENCY_RE.search(src) or DIGIT_OR_CURRENCY_RE.search(dst):
        if span_p is None or span_p >= 0.35:
            return False

    # Negation / polarity lock (forbid flipping yes/no/not/niet/geen silently).
    f_toks = {t.lower().strip(".,!?;:") for t in from_words}
    t_toks = {t.lower().strip(".,!?;:") for t in to_words}
    if (f_toks ^ t_toks) & _POLARITY_WORDS:
        if span_p is None or span_p >= 0.35:
            return False

    # Lexical similarity OR exact Context Pack match fence.
    if dst.lower() in context_terms_lower:
        return True
    sim = difflib.SequenceMatcher(None, src.lower(), dst.lower()).ratio()
    return sim >= 0.45


def apply_validated_edits(raw_text: str, edits: Sequence[dict]) -> Tuple[str, List[dict]]:
    """Apply non-overlapping exact-span replacements cleanly while keeping `raw_text` untouched."""
    if not edits:
        return raw_text, []
    positioned: List[Tuple[int, int, dict]] = []
    occupied: List[Tuple[int, int]] = []
    for edit in edits:
        src = str(edit["from"])
        idx = raw_text.find(src)
        if idx == -1:
            continue
        end = idx + len(src)
        if any(not (end <= s or idx >= e) for s, e in occupied):
            continue
        occupied.append((idx, end))
        positioned.append((idx, end, edit))
    if not positioned:
        return raw_text, []
    positioned.sort(key=lambda x: x[0], reverse=True)
    repaired = raw_text
    for start, end, edit in positioned:
        repaired = repaired[:start] + str(edit["to"]) + repaired[end:]
    applied = [x[2] for x in sorted(positioned, key=lambda x: x[0])]
    return repaired, applied


def should_promote_to_glossary(edit: dict, context_terms_lower: Set[str]) -> bool:
    """Only promote high-confidence exact Context Pack fixes to live session hotwords."""
    to_val = str(edit.get("to") or "").strip()
    conf = float(edit.get("confidence") or 0.0)
    return bool(to_val and conf >= 0.85 and to_val.lower() in context_terms_lower)


class LiveTranscriptRepairer:
    """Confidence-gated live repair engine backed by deterministic checks + Tier-A P1 LLM."""

    def __init__(self, cfg: ServerConfig, router: LlmPriorityRouter):
        self.cfg = cfg
        self.router = router

    async def repair_segment(
        self,
        *,
        raw_text: str,
        words: Optional[Sequence[dict]] = None,
        avg_logprob: Optional[float] = None,
        confidence_source: Optional[str] = None,
        flagged_spans: Optional[Sequence[str]] = None,
        context_terms: Optional[Sequence[str]] = None,
        glossary_terms: Optional[Sequence[str]] = None,
        attendee_names: Optional[Sequence[str]] = None,
        prev_lines: Optional[Sequence[str]] = None,
        denylist: Optional[Sequence[dict]] = None,
        use_llm: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        text = str(raw_text or "").strip()
        if not text:
            return {
                "ok": True,
                "edits": [],
                "repaired_text": text,
                "needs_agent_lookup": False,
                "flagged_spans": [],
                "model": self.cfg.llm_model_name,
                "latency_ms": 0,
            }

        terms = _normalize_context_terms(context_terms, glossary_terms, attendee_names)
        terms_lower = {t.lower() for t in terms}
        deny = _normalize_denylist(denylist)

        det_flags, fuzzy_hits = detect_suspect_spans(
            text,
            words=words,
            avg_logprob=avg_logprob,
            confidence_source=confidence_source,
            context_terms=terms,
            low_prob_whisper=self.cfg.repair_low_prob_whisper,
            low_prob_tdt=self.cfg.repair_low_prob_tdt,
            low_avg_logprob=self.cfg.repair_low_avg_logprob,
        )
        merged_flags = list(dict.fromkeys([*(flagged_spans or []), *det_flags]))[:12]

        if not merged_flags:
            return {
                "ok": True,
                "edits": [],
                "repaired_text": text,
                "needs_agent_lookup": False,
                "flagged_spans": [],
                "model": "gate-bypass",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        # Stage 2A (0 LLM tokens!): deterministic fix for unambiguous edit-distance-1 proper-noun hits.
        cand_edits: List[dict] = []
        used_fuzzy_surfs: Set[str] = set()
        # Group fuzzy hits by surface span to detect ambiguity (>1 candidate term matching same span).
        by_surf: Dict[str, List[Tuple[str, str, int, float]]] = {}
        for h in fuzzy_hits:
            by_surf.setdefault(h[0], []).append(h)

        ambiguous_fuzzy = False
        for surf, matches in by_surf.items():
            if len(matches) == 1 and matches[0][2] == 1 and len(matches[0][1]) >= 4:
                _s, canon, _d, ratio = matches[0]
                if validate_edit(
                    text,
                    from_text=surf,
                    to_text=canon,
                    context_terms_lower=terms_lower,
                    denylist=deny,
                    words=words,
                    confidence_source=confidence_source,
                ):
                    cand_edits.append(
                        {
                            "id": f"rep_{uuid.uuid4().hex[:8]}",
                            "from": surf,
                            "to": canon,
                            "confidence": round(min(0.95, max(0.86, ratio)), 3),
                            "reason": "fuzzy_entity",
                            "source": "context",
                            "evidence_ref": canon,
                        }
                    )
                    used_fuzzy_surfs.add(surf.lower())
            elif len(matches) > 1:
                ambiguous_fuzzy = True

        remaining_flags = [f for f in merged_flags if f.lower() not in used_fuzzy_surfs]
        needs_agent_lookup = ambiguous_fuzzy

        # Stage 2B: Tier-A P2 span-only LLM repair ONLY for remaining unresolved suspect spans
        # (yields cleanly whenever P0 rescue or P1 live translation is active!).
        model_used = "deterministic-fuzzy"
        if remaining_flags and use_llm:
            hint_lines = [f"- '{s}' might be '{c}'" for s, c, _d, _r in fuzzy_hits[:6]]
            prev_block = "\n".join(list(prev_lines or [])[-2:])
            system_prompt = (
                "You perform minimal, conservative speech-to-text span repairs.\n"
                "Output ONLY raw JSON matching:\n"
                '{"edits":[{"from":"exact substring","to":"fixed text","confidence":0.0,"reason":"acoustic|fuzzy_entity|context","source":"context|glossary|meeting"}],"needs_agent_lookup":false}\n'
                "Rules:\n"
                "- Fix ONLY clearly misheard names, acronyms, technical terms, or garbled flagged spans.\n"
                "- NEVER rewrite sentences, paraphrase, or change numbers/dates/negations.\n"
                "- `from` MUST be copied verbatim from the raw utterance.\n"
                "- If unsure, return `\"edits\":[]` and set `\"needs_agent_lookup\":true`."
            )
            user_prompt = (
                f"Context terms: {', '.join(terms[:36]) or '(none)'}\n"
                f"Previous lines:\n{prev_block or '(none)'}\n\n"
                f"Raw utterance: {text}\n"
                f"Flagged spans: {', '.join(remaining_flags)}\n"
                + (f"Fuzzy hints:\n" + "\n".join(hint_lines) + "\n" if hint_lines else "")
                + "Return JSON now."
            )
            try:
                raw_resp, _ms = await self.router.complete(
                    priority=2,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=220,
                    temperature=0.1,
                    json_mode=True,
                    timeout_s=12.0,
                )
                model_used = self.cfg.llm_model_name
                parsed = extract_json_object(raw_resp) or {}
                if bool(parsed.get("needs_agent_lookup", False)):
                    needs_agent_lookup = True
                raw_edits = parsed.get("edits")
                if isinstance(raw_edits, list):
                    for item in raw_edits[:5]:
                        if not isinstance(item, dict):
                            continue
                        f_txt = str(item.get("from") or "").strip()
                        t_txt = str(item.get("to") or "").strip()
                        conf = max(0.0, min(1.0, float(item.get("confidence") or 0.7)))
                        reason = str(item.get("reason") or "context").strip()[:40]
                        source = str(item.get("source") or "context").strip()[:32]
                        ev_ref = item.get("evidence_ref")
                        if validate_edit(
                            text,
                            from_text=f_txt,
                            to_text=t_txt,
                            context_terms_lower=terms_lower,
                            denylist=deny,
                            words=words,
                            confidence_source=confidence_source,
                        ):
                            cand_edits.append(
                                {
                                    "id": f"rep_{uuid.uuid4().hex[:8]}",
                                    "from": f_txt,
                                    "to": t_txt,
                                    "confidence": round(conf, 3),
                                    "reason": reason,
                                    "source": source,
                                    "evidence_ref": str(ev_ref)[:120] if ev_ref else None,
                                }
                            )
            except LlmBusyError:
                logger.debug("Tier-A LLM repair yielded to active P0/P1 traffic")
            except Exception as exc:
                logger.debug("Tier-A LLM repair skipped (%s)", exc)
                needs_agent_lookup = bool(remaining_flags)
        elif remaining_flags and not use_llm:
            needs_agent_lookup = True

        repaired_text, applied_edits = apply_validated_edits(text, cand_edits)
        return {
            "ok": True,
            "edits": applied_edits,
            "repaired_text": repaired_text,
            "needs_agent_lookup": bool(needs_agent_lookup),
            "flagged_spans": merged_flags,
            "model": model_used,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
