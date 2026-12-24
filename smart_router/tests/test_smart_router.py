"""Unit and integration tests for SmartRouter and SmartRouterUI."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai

ROUTER_DIR = Path(__file__).resolve().parents[1]
UI_DIR = ROUTER_DIR.parent / "smart_router_ui"
if not UI_DIR.exists():
    UI_DIR = Path.home() / ".hermes" / "plugins" / "smart_router_ui"

if "smart_router" not in sys.modules:
    _pkg = types.ModuleType("smart_router")
    _pkg.__path__ = [str(ROUTER_DIR)]
    sys.modules["smart_router"] = _pkg

_ui_spec = importlib.util.spec_from_file_location("smart_router_ui", str(UI_DIR / "__init__.py"))
assert _ui_spec and _ui_spec.loader
_ui_mod = importlib.util.module_from_spec(_ui_spec)
sys.modules["smart_router_ui"] = _ui_mod
_ui_spec.loader.exec_module(_ui_mod)

from smart_router.client import SmartRouterClient
from smart_router.discovery import ModelDiscovery, _parse_models_payload, classify_model_prior
from smart_router.router import SmartRouter
from smart_router.store import RouterStore
from smart_router_ui import format_limits_table


class SmartRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_router.db"
        self.store = RouterStore(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _seed_models(self) -> None:
        self.store.upsert_discovered_models(
            [
                {
                    "provider": "local-fast",
                    "model_id": "local-fast",
                    "base_url": "http://zephyrus:8083/v1",
                    "is_local": True,
                    "tier": "local-fast",
                    "n_ctx": 65536,
                    "cost_prior": 0.01,
                },
                {
                    "provider": "local-balanced",
                    "model_id": "local-coder",
                    "base_url": "http://legion:8081/v1",
                    "is_local": True,
                    "tier": "local-balanced",
                    "n_ctx": 131072,
                    "cost_prior": 0.02,
                },
                {
                    "provider": "groq",
                    "model_id": "llama-3.3-70b-versatile",
                    "base_url": "https://api.groq.com/openai/v1",
                    "api_key_env": "GROQ_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 131072,
                    "cost_prior": 0.3,
                },
                {
                    "provider": "openrouter",
                    "model_id": "anthropic/claude-opus-5.6",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-deep",
                    "n_ctx": 200000,
                    "cost_prior": 2.0,
                },
            ]
        )

    def test_prior_classification_and_parsing(self) -> None:
        tier, cost = classify_model_prior(
            provider="openrouter",
            model_id="google/gemini-flash-free",
            is_local=False,
            default_tier="cloud-balanced",
        )
        self.assertEqual(tier, "cloud-fast")
        self.assertLessEqual(cost, 0.3)

        parsed = _parse_models_payload(
            {"data": [{"id": "new-model-9b", "meta": {"n_ctx": 65536}}]},
            {"name": "local-fast", "base_url": "http://zephyrus:8083/v1", "is_local": True},
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["model_id"], "new-model-9b")
        self.assertEqual(parsed[0]["n_ctx"], 65536)

    def test_secret_forces_local_and_sticky_session(self) -> None:
        self._seed_models()
        discovery = MagicMock(spec=ModelDiscovery)
        discovery.refresh_if_needed.side_effect = lambda **_kw: self.store.list_models()
        router = SmartRouter(self.store, discovery)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test", "OPENROUTER_API_KEY": "test"}):
            cands, _ = router.select_candidates(
                requested_model="auto",
                messages=[{"role": "user", "content": "check http://legion.tailc4d4bc.ts.net/hermes with sk-1234567890abcdefghij12345"}],
                session_id="sess-secret",
            )
            self.assertTrue(cands)
            self.assertTrue(all(c["is_local"] for c in cands))

            # Sticky session preference
            self.store.set_sticky_model("sess-1", "BALANCED", "local-balanced", "local-coder")
            cands2, _ = router.select_candidates(
                requested_model="auto",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-1",
            )
            self.assertEqual(cands2[0]["model_id"], "local-coder")

            # Consecutive tool failures (>=2) breaks stickiness
            self.store.record_tool_failure("sess-1", "local-balanced", "local-coder", failed=True)
            self.store.record_tool_failure("sess-1", "local-balanced", "local-coder", failed=True)
            sticky = self.store.get_sticky_model("sess-1")
            self.assertEqual(sticky["consecutive_tool_failures"], 2)

    def test_rate_limit_429_triggers_cooldown_and_escalation(self) -> None:
        self._seed_models()
        discovery = MagicMock(spec=ModelDiscovery)
        discovery.refresh_if_needed.side_effect = lambda **_kw: self.store.list_models()
        router = SmartRouter(self.store, discovery)
        client = SmartRouterClient(store=self.store, router=router, session_id="sess-429")

        served_events: list[str] = []
        client._client.event_hooks["response"].append(
            lambda r: served_events.append(r.headers.get("x-litellm-model-name"))
        )

        # First upstream call raises 429; second succeeds
        req = httpx.Request("POST", "http://zephyrus:8083/v1/chat/completions")
        resp_429 = httpx.Response(429, headers={"retry-after": "15"}, request=req)
        err_429 = openai.RateLimitError("rate limited", response=resp_429, body=None)

        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

        mock_upstream_1 = MagicMock()
        mock_upstream_1.chat.completions.create.side_effect = err_429

        mock_upstream_2 = MagicMock()
        def _ok_create(**_kw):
            client._client.emit_served_model("local-balanced/local-coder", status_code=200)
            return ok_resp
        mock_upstream_2.chat.completions.create.side_effect = _ok_create

        with patch.object(client, "_get_upstream_client", side_effect=[mock_upstream_1, mock_upstream_2]):
            res = client.chat.completions.create(
                model="local",
                messages=[{"role": "user", "content": "hi"}],
            )

        self.assertEqual(res.choices[0].message.content, "ok")
        self.assertIn("local-balanced/local-coder", served_events)

        summary = self.store.get_limits_summary()
        fast_row = next(r for r in summary if r["provider"] == "local-fast")
        self.assertGreater(fast_row["cooldown_remaining_s"], 0.0)
        self.assertEqual(fast_row["errors_429"], 1)

        table = format_limits_table(summary)
        self.assertIn("cooldown", table)
        self.assertIn("local-coder", table)


if __name__ == "__main__":
    unittest.main()
