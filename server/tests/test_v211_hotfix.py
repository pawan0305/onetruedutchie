"""Regression tests for OneTrueDutchie v2.1.1 translation hotfix (privacy-safe synthetic data)."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import httpx

SERVER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_ROOT))

from app.config import ServerConfig
from app.gpu_manager import build_llama_cmd
from app.llm_router import LlmBusyError, LlmPriorityRouter
from app.pipeline import StreamingPipeline
from app.translator import LocalTranslator


class SpecGuardTests(unittest.TestCase):
    def test_ngram_mod_disabled_when_ngl_below_32(self):
        cfg = ServerConfig()
        argv_split = build_llama_cmd(cfg, ngl=24, kv_type="q4_0", with_spec=True)
        self.assertNotIn("--spec-type", argv_split)
        self.assertNotIn("ngram-mod", argv_split)

    def test_ngram_mod_enabled_when_ngl_full_gpu(self):
        cfg = ServerConfig()
        argv_full = build_llama_cmd(cfg, ngl=36, kv_type="q8_0", with_spec=True)
        self.assertIn("--spec-type", argv_full)
        self.assertIn("ngram-mod", argv_full)


class RouterHotfixTests(unittest.TestCase):
    def test_read_timeout_never_restarts_llama(self):
        class StubLlama:
            is_running = True
            restart_calls = 0

            async def ensure_running(self, override_ngl=None):
                pass

            def touch(self):
                pass

            async def restart(self, reason=""):
                self.restart_calls += 1

        async def _run():
            llama = StubLlama()
            router = LlmPriorityRouter(ServerConfig(), llama)  # type: ignore[arg-type]
            try:
                router._client.post = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
                with self.assertRaisesRegex(RuntimeError, "llm_timeout"):
                    await router.complete(priority=1, messages=[{"role": "user", "content": "hi"}], timeout_s=1.0)
                self.assertEqual(llama.restart_calls, 0)
            finally:
                await router.close()

        asyncio.run(_run())

    def test_connect_error_restarts_once_and_recovers(self):
        class StubLlama:
            is_running = False
            restart_calls = 0

            async def ensure_running(self, override_ngl=None):
                pass

            def touch(self):
                pass

            async def restart(self, reason=""):
                self.restart_calls += 1
                self.is_running = True

        async def _run():
            llama = StubLlama()
            router = LlmPriorityRouter(ServerConfig(), llama)  # type: ignore[arg-type]
            try:
                ok_resp = httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "Hello"}}]},
                    request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"),
                )
                router._client.post = AsyncMock(side_effect=[httpx.ConnectError("refused"), ok_resp])
                txt, _ms = await router.complete(priority=1, messages=[{"role": "user", "content": "hi"}])
                self.assertEqual(txt, "Hello")
                self.assertEqual(llama.restart_calls, 1)
            finally:
                await router.close()

        asyncio.run(_run())

    def test_four_tier_priority_and_p1_uses_free_slot(self):
        class StubLlama:
            is_running = True

            async def ensure_running(self, override_ngl=None):
                pass

            def touch(self):
                pass

        async def _run():
            router = LlmPriorityRouter(ServerConfig(), StubLlama())  # type: ignore[arg-type]
            captured = []

            async def fake_post(url, json=None, timeout=None):
                captured.append(json)
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "ok"}}]},
                    request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"),
                )

            try:
                router._client.post = fake_post  # type: ignore[method-assign]
                # P1 uses id_slot=None so any free slot handles translation!
                await router.complete(priority=1, messages=[{"role": "user", "content": "nl"}])
                self.assertNotIn("id_slot", captured[-1])
                # P0 pins slot 0.
                await router.complete(priority=0, messages=[{"role": "user", "content": "ask"}])
                self.assertEqual(captured[-1].get("id_slot"), 0)
                # P2 repair yields when P1 active.
                router._p1_active = 1
                with self.assertRaises(LlmBusyError):
                    await router.complete(priority=2, messages=[{"role": "user", "content": "fix"}])
                router._p1_active = 0
                # P3 pulse yields when P2 active.
                router._p2_active = 1
                with self.assertRaises(LlmBusyError):
                    await router.complete(priority=3, messages=[{"role": "user", "content": "pulse"}])
                router._p2_active = 0
                # P1 semaphore allows full llm_concurrency (2)!
                self.assertEqual(router._p1_sem._value, 2)
            finally:
                await router.close()

        asyncio.run(_run())


class TranslatorHotfixTests(unittest.TestCase):
    def test_retries_once_on_empty_then_succeeds(self):
        class FakeRouter:
            calls = 0

            async def complete(self, **_kwargs):
                self.calls += 1
                return ("", 10) if self.calls == 1 else ("We are checking the schedule tomorrow.", 25)

        async def _run():
            tr = LocalTranslator(ServerConfig(), None, router=FakeRouter())  # type: ignore[arg-type]
            out, _ms = await tr.translate_segment(
                "We kijken morgen naar de planning.",
                "English",
                "nl",
                [],
            )
            self.assertEqual(out, "We are checking the schedule tomorrow.")
            self.assertEqual(tr.router.calls, 2)  # type: ignore[attr-defined]

        asyncio.run(_run())

    def test_raises_instead_of_returning_verbatim_dutch(self):
        src = "We moeten dit morgen zeker goed nakijken."

        class EchoRouter:
            async def complete(self, **_kwargs):
                return src, 15

        async def _run():
            tr = LocalTranslator(ServerConfig(), None, router=EchoRouter())  # type: ignore[arg-type]
            with self.assertRaisesRegex(RuntimeError, "translation_unchanged"):
                await tr.translate_segment(src, "English", "nl", [])

        asyncio.run(_run())


class RepairEventGuardTests(unittest.TestCase):
    def test_repair_omits_english_when_queue_busy(self):
        sent = []

        class BusyRouter:
            def has_high_priority_active(self):
                return True

        class StubTranslator:
            router = BusyRouter()

            async def translate_segment(self, *args, **kwargs):
                raise AssertionError("must not re-translate when high priority queue is busy")

        class StubRepairer:
            async def repair_segment(self, **_kwargs):
                return {
                    "edits": [{"id": "e1", "from": "Kubernetis", "to": "Kubernetes", "confidence": 0.9, "reason": "fuzzy_entity", "source": "context"}],
                    "repaired_text": "We testen Kubernetes morgen.",
                    "needs_agent_lookup": False,
                    "flagged_spans": ["Kubernetis"],
                }

        class StubCfg:
            translate = True
            target_language = "English"
            context_terms = ["Kubernetes"]
            glossary_terms = []
            attendee_names = []
            repair_denylist = []

        async def _run():
            pipe = object.__new__(StreamingPipeline)
            pipe._closed = False
            pipe.scfg = StubCfg()  # type: ignore[assignment]
            pipe.translator = StubTranslator()  # type: ignore[assignment]
            pipe.repairer = StubRepairer()  # type: ignore[assignment]
            pipe.send_json = lambda obj: _collect(sent, obj)  # type: ignore[assignment]
            await pipe._repair_and_emit(
                seg_id="seg-1",
                raw_text="We testen Kubernetis morgen.",
                words=[],
                avg_logprob=-0.2,
                confidence_source="whisper_dtw",
                language="nl",
                speaker="Speaker 1",
                context_lines=[],
            )

        async def _collect(lst, obj):
            lst.append(obj)

        asyncio.run(_run())
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["type"], "segment_repaired")
        self.assertNotIn("english", sent[0])


if __name__ == "__main__":
    unittest.main()
