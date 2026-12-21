"""Unit tests for OneTrueDutchie v2.1.0 confidence-gated live transcript repair (privacy-safe synthetic data)."""

from __future__ import annotations

import asyncio
import math
import sys
import unittest
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_ROOT))

from app.config import ServerConfig
from app.repair import (
    LiveTranscriptRepairer,
    apply_validated_edits,
    detect_suspect_spans,
    should_promote_to_glossary,
    validate_edit,
)
from app.stt import _tokens_to_words


class WordConfidenceTests(unittest.TestCase):
    def test_tokens_to_words_uses_min_subword_prob(self):
        tokens = ["▁Ku", "ber", "net", "is", "▁works"]
        timestamps = [0.0, 0.1, 0.2, 0.3, 0.5]
        # Subword "net" has low logprob -> min(exp(lp)) must surface!
        logprobs = [math.log(0.95), math.log(0.92), math.log(0.41), math.log(0.90), math.log(0.97)]
        words = _tokens_to_words(tokens, timestamps, 1.0, logprobs=logprobs)
        self.assertEqual(len(words), 2)
        self.assertEqual(words[0][0].strip(), "Kubernetis")
        self.assertAlmostEqual(words[0][3], 0.41, places=2)
        self.assertEqual(words[1][0].strip(), "works")
        self.assertAlmostEqual(words[1][3], 0.97, places=2)


class SuspectGateTests(unittest.TestCase):
    def test_clean_utterance_bypasses(self):
        words = [
            {"w": "We", "p": 0.99},
            {"w": "reviewed", "p": 0.94},
            {"w": "the", "p": 0.99},
            {"w": "deployment", "p": 0.91},
        ]
        flags, fuzzy = detect_suspect_spans(
            "We reviewed the deployment",
            words=words,
            avg_logprob=-0.12,
            confidence_source="whisper_dtw",
            context_terms=["Kubernetes", "AcmeDB"],
        )
        self.assertEqual(flags, [])
        self.assertEqual(fuzzy, [])

    def test_overconfident_entity_near_miss_caught(self):
        words = [{"w": "Kubernetis", "p": 0.92}, {"w": "cluster", "p": 0.95}]
        flags, fuzzy = detect_suspect_spans(
            "Kubernetis cluster is ready",
            words=words,
            avg_logprob=-0.15,
            confidence_source="whisper_dtw",
            context_terms=["Kubernetes", "CoreDNS"],
        )
        self.assertIn("Kubernetis", flags)
        self.assertEqual(fuzzy[0][1], "Kubernetes")

    def test_low_tdt_prob_and_low_segment_logprob(self):
        words = [{"w": "DigiDee", "p": 0.52}, {"w": "works", "p": 0.94}]
        flags, _ = detect_suspect_spans(
            "DigiDee works",
            words=words,
            confidence_source="tdt_logprob",
        )
        self.assertEqual(flags, ["DigiDee"])

        flags_seg, _ = detect_suspect_spans(
            "Garbled segment text",
            words=[],
            avg_logprob=-0.72,
            confidence_source="segment_only",
        )
        self.assertTrue(len(flags_seg) == 1)


class ValidatorAndApplyTests(unittest.TestCase):
    def test_blocks_hallucination_numbers_negations_and_denylist(self):
        ctx = {"kubernetes", "acmedb"}
        deny = {("kubernetis", "kubernetes")}
        # Verbatim required
        self.assertFalse(
            validate_edit("Hello world", from_text="Missing", to_text="Kubernetes", context_terms_lower=ctx, denylist=set())
        )
        # Denylist honored
        self.assertFalse(
            validate_edit("Kubernetis node", from_text="Kubernetis", to_text="Kubernetes", context_terms_lower=ctx, denylist=deny)
        )
        # Number lock (unless p < 0.35)
        self.assertFalse(
            validate_edit(
                "Budget is 500",
                from_text="500",
                to_text="5000",
                context_terms_lower=ctx,
                denylist=set(),
                words=[{"w": "500", "p": 0.80}],
                confidence_source="whisper_dtw",
            )
        )
        # Negation polarity lock
        self.assertFalse(
            validate_edit(
                "We do not agree",
                from_text="do not agree",
                to_text="do agree",
                context_terms_lower=ctx,
                denylist=set(),
                words=[{"w": "not", "p": 0.72}],
                confidence_source="whisper_dtw",
            )
        )
        # Dutch negation lock
        self.assertFalse(
            validate_edit(
                "Dat klopt niet helemaal",
                from_text="niet",
                to_text="wel",
                context_terms_lower=ctx,
                denylist=set(),
                words=[{"w": "niet", "p": 0.85}],
                confidence_source="whisper_dtw",
            )
        )
        # Valid exact context entity fix allowed
        self.assertTrue(
            validate_edit("Check Kubernetis", from_text="Kubernetis", to_text="Kubernetes", context_terms_lower=ctx, denylist=set())
        )

    def test_apply_validated_edits_non_overlapping(self):
        edits = [
            {"id": "1", "from": "Kubernetis", "to": "Kubernetes"},
            {"id": "2", "from": "AcmDB", "to": "AcmeDB"},
            {"id": "3", "from": "AcmDB node", "to": "bad overlap"},
        ]
        repaired, applied = apply_validated_edits("Check Kubernetis and AcmDB node.", edits)
        self.assertEqual(repaired, "Check Kubernetes and AcmeDB node.")
        self.assertEqual(len(applied), 2)


class RepairPipelineTests(unittest.TestCase):
    def test_deterministic_fuzzy_fix_uses_zero_llm_calls(self):
        class FailIfCalledRouter:
            async def complete(self, **_kwargs):
                raise AssertionError("LLM must not be called for unambiguous dist-1 context match")

        repairer = LiveTranscriptRepairer(ServerConfig(), FailIfCalledRouter())  # type: ignore[arg-type]
        res = asyncio.run(
            repairer.repair_segment(
                raw_text="Let's check the Kubernetis deployment",
                words=[{"w": "Kubernetis", "p": 0.90}],
                confidence_source="whisper_dtw",
                context_terms=["Kubernetes"],
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["repaired_text"], "Let's check the Kubernetes deployment")
        self.assertEqual(len(res["edits"]), 1)
        self.assertEqual(res["model"], "deterministic-fuzzy")
        self.assertTrue(should_promote_to_glossary(res["edits"][0], {"kubernetes"}))

    def test_llm_repair_filters_hallucination_and_flags_agent_lookup(self):
        class FakeRouter:
            async def complete(self, **_kwargs):
                return (
                    '{"edits":['
                    '{"from":"Akmey","to":"AcmeDB","confidence":0.88,"reason":"context","source":"glossary"},'
                    '{"from":"50","to":"500","confidence":0.99,"reason":"guess","source":"context"}'
                    '],"needs_agent_lookup":true}',
                    42,
                )

        repairer = LiveTranscriptRepairer(ServerConfig(), FakeRouter())  # type: ignore[arg-type]
        res = asyncio.run(
            repairer.repair_segment(
                raw_text="Akmey costs 50 euros",
                words=[{"w": "Akmey", "p": 0.44}, {"w": "50", "p": 0.91}],
                confidence_source="whisper_dtw",
                context_terms=["AcmeDB"],
            )
        )
        self.assertEqual(res["repaired_text"], "AcmeDB costs 50 euros")
        self.assertEqual(len(res["edits"]), 1)
        self.assertTrue(res["needs_agent_lookup"])


if __name__ == "__main__":
    unittest.main()
