"""Local GPU LLM client (on-demand managed llama-server) for context-aware live translation."""

from __future__ import annotations

import logging
import re
import time
from typing import List, Optional, Sequence, Tuple

from .config import ServerConfig, filter_glossary_terms
from .gpu_manager import ManagedLlamaServer
from .llm_router import LlmPriorityRouter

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

WORD_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ]+", re.UNICODE)

# High-precision Dutch tokens that rarely appear in pure English utterances.
# Catches mixed NL+EN code-switched segments where dominant LID returned "en".
_NL_CUE_WORDS = frozenset({
    "eigenlijk", "gewoon", "misschien", "kunnen", "hebben", "moeten", "willen",
    "zijn", "niet", "voor", "ook", "nog", "wel", "graag", "afspraak", "vraag",
    "volgende", "omdat", "dus", "maar", "heel", "even", "kijken", "doen", "gaan",
    "zullen", "wordt", "worden", "deze", "onze", "jullie", "wij", "het", "een",
    "dat", "wat", "hoe", "waarom", "wanneer", "trouwens", "inderdaad", "klopt",
    "precies", "goed", "zeker", "beter", "anders", "altijd", "nooit", "alweer",
    "bezig", "denken", "vinden", "zeggen", "weten", "maken", "laten", "krijgen",
})

# High-precision English tokens inside an NL-tagged utterance when target is Dutch.
_EN_CUE_WORDS = frozenset({
    "the", "with", "that", "have", "this", "from", "about", "would", "could",
    "should", "which", "because", "already", "actually", "maybe", "going", "need",
    "want", "just", "think", "really", "always", "never", "today", "tomorrow",
    "meeting", "update", "issue", "please", "thanks", "thank", "between",
})


def languages_match(detected_code: Optional[str], target_language: str) -> bool:
    if not detected_code:
        return False
    det = detected_code.strip().lower().split("-", 1)[0]
    tgt_low = target_language.strip().lower()
    tgt_code = LANG_NAME_TO_CODE.get(tgt_low, tgt_low[:2])
    return det == tgt_code


def needs_mixed_language_translation(
    text: str,
    detected_code: Optional[str],
    target_language: str,
) -> bool:
    """Detect code-switched NL<->EN utterances where dominant LID wrongly matches target."""
    if not text or not text.strip():
        return False
    if not languages_match(detected_code, target_language):
        return True
    tgt_low = target_language.strip().lower()
    tgt_code = LANG_NAME_TO_CODE.get(tgt_low, tgt_low[:2])
    words = [w.lower() for w in WORD_TOKEN_RE.findall(text)]
    if len(words) < 3:
        return False
    if tgt_code == "en":
        nl_hits = sum(1 for w in words if w in _NL_CUE_WORDS)
        return nl_hits >= 2 or (len(words) <= 5 and nl_hits >= 1)
    if tgt_code == "nl":
        en_hits = sum(1 for w in words if w in _EN_CUE_WORDS)
        return en_hits >= 2 or (len(words) <= 6 and en_hits >= 2)
    return False


class LocalTranslator:
    """Fast, context-aware P1 local GPU translator routed through LlmPriorityRouter."""

    def __init__(
        self,
        cfg: ServerConfig,
        llama: ManagedLlamaServer,
        router: Optional[LlmPriorityRouter] = None,
    ):
        self.cfg = cfg
        self.llama = llama
        self.router = router or LlmPriorityRouter(cfg, llama)
        self._owns_router = router is None

    async def close(self) -> None:
        if self._owns_router:
            await self.router.close()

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
        glossary_terms: Optional[Sequence[str]] = None,
    ) -> Tuple[str, int]:
        cleaned = text.strip()
        if not cleaned:
            return "", 0
        if not needs_mixed_language_translation(cleaned, detected_language, target_language):
            return cleaned, 0

        glossary = filter_glossary_terms(glossary_terms or [], max_terms=24)
        glossary_line = (
            f"\n- Keep these domain terms/names spelled accurately: {', '.join(glossary)}."
            if glossary
            else ""
        )
        system_prompt = (
            f"You are a live meeting interpreter translating spoken utterances into natural, idiomatic {target_language}.\n"
            f"Rules:\n"
            f"- Translate ONLY the final utterance marked [TRANSLATE]. Use [CONTEXT] purely to resolve pronouns, jargon, and tone — NEVER include or repeat [CONTEXT] in your output.\n"
            f"- Output ONLY the {target_language} translation. No labels, no quotes, no speaker name, no explanations.\n"
            f"- If already purely in {target_language}, return it cleanly with fixed punctuation.\n"
            f"- Keep names, numbers, dates, and technical acronyms intact.\n"
            f"- For mixed-language speech (e.g. Dutch with English tech terms), produce smooth natural {target_language}.{glossary_line}"
        )

        if context_lines:
            ctx_block = "\n".join(context_lines[-4:])
            spk_prefix = f"{speaker}: " if speaker else ""
            user_prompt = f"[CONTEXT]\n{ctx_block}\n\n[TRANSLATE]\n{spk_prefix}{cleaned}"
        else:
            user_prompt = f"[TRANSLATE]\n{cleaned}"

        out, elapsed_ms = await self.router.complete(
            priority=1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=384,
            temperature=0.15,
            timeout_s=25.0,
        )
        out = out.strip()
        for prefix in ("[TRANSLATE]", "Translation:"):
            if out.startswith(prefix):
                out = out[len(prefix) :].strip()
        if speaker and out.startswith(f"{speaker}:"):
            out = out[len(speaker) + 1 :].strip()
        if len(out) >= 2 and out[0] == '"' and out[-1] == '"':
            out = out[1:-1].strip()
        return out or cleaned, elapsed_ms
