"""Unit tests for OneTrueDutchie v2.0 server logic (no GPU, no network downloads, synthetic privacy-safe data)."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SERVER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_ROOT))

from app.config import ServerConfig, filter_glossary_terms
from app.embedder import _mean_pool_l2
from app.llm_router import (
    LlmBusyError,
    LlmPriorityRouter,
    extract_json_object,
    filter_valid_aliases,
    format_aliased_segments,
    strip_think_and_fences,
)
from app.polish import _match_existing_segment_id
from app.smart_turn import EXPECTED_FRAMES, N_MELS, _build_whisper_mel_filters, _whisper_log_mel
from app.translator import needs_mixed_language_translation


class GlossaryFilterTests(unittest.TestCase):
    def test_filters_ui_chrome_urls_emails_dupes(self):
        raw = [
            "Mute",
            "Share Screen",
            "https://example.com",
            "user@example.com",
            "12345",
            "Q3-ARR",
            "q3-arr",
            "Kubernetes",
            "a",
            "x" * 60,
            "  CoreDNS  ",
        ]
        res = filter_glossary_terms(raw, max_terms=10)
        self.assertEqual(res, ["Q3-ARR", "Kubernetes", "CoreDNS"])


class MixedLanguageTests(unittest.TestCase):
    def test_pure_english_skipped(self):
        self.assertFalse(needs_mixed_language_translation("Let us review the deployment schedule today.", "en", "English"))

    def test_dutch_tagged_triggers(self):
        self.assertTrue(needs_mixed_language_translation("We kijken morgen naar de planning.", "nl", "English"))

    def test_mixed_nl_en_mislabeled_en_triggers(self):
        self.assertTrue(needs_mixed_language_translation("So we moeten eigenlijk gewoon even deployen.", "en", "English"))

    def test_short_mixed_turn_triggers(self):
        self.assertTrue(needs_mixed_language_translation("Ja precies okay", "en", "English"))

    def test_target_dutch_with_english_clause_triggers(self):
        self.assertTrue(needs_mixed_language_translation("We should update the meeting plan tomorrow.", "nl", "Dutch"))


class RouterHelperTests(unittest.TestCase):
    def test_strip_think_and_fences_and_extract_json(self):
        raw = '<think>hmm</think>\n```json\n{"answer":"ok","cited_aliases":["S1","S99"]}\n```'
        self.assertEqual(strip_think_and_fences(raw), '{"answer":"ok","cited_aliases":["S1","S99"]}')
        obj = extract_json_object(raw)
        self.assertEqual(obj["answer"], "ok")
        self.assertEqual(filter_valid_aliases(obj["cited_aliases"], {"S1", "S2"}), ["S1"])

    def test_format_aliased_segments_trims_and_validates(self):
        segs = [
            {"alias": "S1", "speaker": "Speaker A", "text": "Hallo wereld", "english": "Hello world"},
            {"alias": "S2", "speaker": "You", "text": "Sounds good", "is_self": True},
        ]
        txt, valid, ordered = format_aliased_segments(segs, max_segments=10, max_chars=500)
        self.assertIn("[S1] Speaker A: Hello world (orig: Hallo wereld)", txt)
        self.assertIn("[S2] You: Sounds good", txt)
        self.assertEqual(valid, {"S1", "S2"})
        self.assertEqual(ordered, ["S1", "S2"])

    def test_p2_yields_when_p0_active(self):
        class DummyLlama:
            async def ensure_running(self, override_ngl=None):
                pass
            def touch(self):
                pass

        async def _run():
            router = LlmPriorityRouter(ServerConfig(), DummyLlama())  # type: ignore[arg-type]
            try:
                router._p0_active = 1
                with self.assertRaises(LlmBusyError):
                    await router.complete(priority=2, messages=[{"role": "user", "content": "hi"}])
            finally:
                await router.close()

        asyncio.run(_run())


class AudioAndEmbedMathTests(unittest.TestCase):
    def test_whisper_log_mel_shape_and_finite(self):
        mel = _build_whisper_mel_filters()
        hann = np.hanning(401)[:-1].astype(np.float32)
        t = np.linspace(0, 2.0, 32000, dtype=np.float32)
        wav = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        out = _whisper_log_mel(wav, mel, hann)
        self.assertEqual(out.shape, (1, N_MELS, EXPECTED_FRAMES))
        self.assertTrue(np.isfinite(out).all())

    def test_mean_pool_l2(self):
        hidden = np.array([[[1.0, 3.0], [3.0, 5.0], [99.0, 99.0]]], dtype=np.float32)
        mask = np.array([[1, 1, 0]], dtype=np.int64)
        pooled = _mean_pool_l2(hidden, mask)
        self.assertEqual(pooled.shape, (1, 2))
        # Mean of [1,3] and [3,5] is [2,4] -> normalized length 1
        self.assertAlmostEqual(float(np.linalg.norm(pooled[0])), 1.0, places=5)
        self.assertAlmostEqual(float(pooled[0, 1] / pooled[0, 0]), 2.0, places=5)


class PolishAndMatchingTests(unittest.TestCase):
    def test_match_existing_segment_id(self):
        existing = [
            {"id": "seg-a", "channel": "sys", "start_ms": 0, "end_ms": 3000},
            {"id": "seg-b", "channel": "mic", "start_ms": 1000, "end_ms": 4000},
        ]
        self.assertEqual(
            _match_existing_segment_id({"channel": "sys", "start_ms": 400, "end_ms": 2900}, existing),
            "seg-a",
        )
        self.assertEqual(
            _match_existing_segment_id({"channel": "mic", "start_ms": 1200, "end_ms": 3800}, existing),
            "seg-b",
        )
        self.assertIsNone(
            _match_existing_segment_id({"channel": "sys", "start_ms": 9000, "end_ms": 11000}, existing)
        )


try:
    import kaldi_native_fbank  # noqa: F401
    import onnxruntime  # noqa: F401

    HAS_SPEAKER_DEPS = True
except Exception:
    HAS_SPEAKER_DEPS = False


@unittest.skipUnless(HAS_SPEAKER_DEPS, "kaldi_native_fbank/onnxruntime not installed in host Python")
class SpeakerV2Tests(unittest.TestCase):
    def test_soft_prior_and_global_clustering_six_speakers(self):
        from app.speakers import SpeakerStore, global_spectral_vbx_cluster, l2_normalize

        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            store = SpeakerStore(Path(td) / "spk.db", model_name="test")
            basis = []
            for _ in range(6):
                v = rng.standard_normal(256).astype(np.float32)
                basis.append(l2_normalize(v))
            store.create_or_update_profile([basis[0]], name="Test Person One")

            # Raw sim ~0.48 against basis[0]: below 0.52 without prior, boosted >=0.52 WITH attendee prior!
            ortho = l2_normalize(rng.standard_normal(256).astype(np.float32) - basis[0] * 0.1)
            ortho = l2_normalize(ortho - float(np.dot(ortho, basis[0])) * basis[0])
            probe = l2_normalize(0.48 * basis[0] + float(np.sqrt(1.0 - 0.48**2)) * ortho)
            p_no, _, _ = store.match_known_ex(probe, threshold=0.52, attendee_names=[])
            p_yes, raw_sc, used_prior = store.match_known_ex(probe, threshold=0.52, attendee_names=["Test Person One"])
            self.assertIsNone(p_no)
            self.assertIsNotNone(p_yes)
            self.assertTrue(used_prior)
            self.assertLess(raw_sc, 0.52)

            # Below 0.46 hard floor: MUST NOT match even with attendee prior!
            low_probe = l2_normalize(0.42 * basis[0] + float(np.sqrt(1.0 - 0.42**2)) * ortho)
            p_low, _, _ = store.match_known_ex(low_probe, threshold=0.52, attendee_names=["Test Person One"])
            self.assertIsNone(p_low)

            # Global spectral + Viterbi clustering over 6 distinct synthetic speakers (beats 4-spk cap!)
            items = []
            t_ms = 0
            for spk in range(6):
                for _ in range(4):
                    noise = rng.standard_normal(256).astype(np.float32) * 0.08
                    items.append((len(items), l2_normalize(basis[spk] + noise), 2.5, t_ms))
                    t_ms += 3000
            out = global_spectral_vbx_cluster(items, store, ServerConfig(), attendee_names=["Test Person One"])
            self.assertEqual(len(out), 24)
            unique_clusters = {v["speaker_cluster_id"] for v in out.values()}
            self.assertGreaterEqual(len(unique_clusters), 5)


if __name__ == "__main__":
    unittest.main()
