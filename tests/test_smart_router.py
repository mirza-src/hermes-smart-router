"""Unit tests for SmartRouter fixes (cloud routing, node/model header capture, sticky scoping, discovery)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai

ROOT_DIR = Path(__file__).resolve().parents[1]
ROUTER_DIR = ROOT_DIR / "smart_router"

if "smart_router" not in sys.modules:
    _pkg = types.ModuleType("smart_router")
    _pkg.__path__ = [str(ROUTER_DIR)]
    sys.modules["smart_router"] = _pkg

from smart_router.client import INTERNAL_REASONING_KW, SmartRouterClient
from smart_router.discovery import _parse_models_payload, classify_model_prior, get_configured_upstreams, is_free_model
from smart_router.router import VIRTUAL_MODELS, SmartRouter, classify_task
from smart_router.store import RouterStore


class SmartRouterFixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self._hermes_home_patch = patch.dict(os.environ, {"HERMES_HOME": self.tmpdir.name}, clear=False)
        self._hermes_home_patch.start()
        self.db_path = Path(self.tmpdir.name) / "test_router.db"
        self.store = RouterStore(self.db_path)

    def tearDown(self) -> None:
        self.store._conn.close()
        self._hermes_home_patch.stop()
        self.tmpdir.cleanup()

    def _make_router(self) -> SmartRouter:
        discovery = MagicMock()
        discovery.refresh_if_needed.side_effect = lambda **_kw: self.store.list_models()
        return SmartRouter(self.store, discovery)

    def _seed_local_and_cloud(self) -> None:
        self.store.upsert_discovered_models(
            [
                {
                    "provider": "local",
                    "model_id": "qwen3.6-35b-a3b",
                    "base_url": "http://127.0.0.1:4000/v1",
                    "is_local": True,
                    "tier": "local-balanced",
                    "n_ctx": 131072,
                    "cost_prior": 0.02,
                },
                {
                    "provider": "local-fast",
                    "model_id": "qwen3-8b",
                    "base_url": "http://zephyrus:8083/v1",
                    "is_local": True,
                    "tier": "local-fast",
                    "n_ctx": 65536,
                    "cost_prior": 0.01,
                },
                {
                    "provider": "groq",
                    "model_id": "llama-3.3-70b-fast",
                    "base_url": "https://api.groq.com/openai/v1",
                    "api_key_env": "GROQ_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 131072,
                    "cost_prior": 0.3,
                },
                {
                    "provider": "openrouter",
                    "model_id": "openai/gpt-5.4",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-balanced",
                    "n_ctx": 200000,
                    "cost_prior": 1.0,
                },
                {
                    "provider": "openrouter",
                    "model_id": "anthropic/claude-opus-4.6",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-deep",
                    "n_ctx": 200000,
                    "cost_prior": 2.0,
                },
            ]
        )

    def test_on_http_response_prefers_node_and_model_headers(self) -> None:
        class _FakeAgent:
            def __init__(self) -> None:
                self.last_served_model = ""

        router = self._make_router()
        agent = _FakeAgent()
        client = SmartRouterClient(
            store=self.store,
            router=router,
            session_id="sess-hdr",
            agent_ref=weakref.ref(agent),
        )
        emitted: list[str] = []
        client._client.event_hooks["response"].append(
            lambda r: emitted.append(r.headers.get("x-litellm-model-name"))
        )

        upstream = client._get_upstream_client("local", "http://127.0.0.1:4000/v1", "local")
        hook = upstream._client.event_hooks["response"][0]
        req = httpx.Request("POST", "http://127.0.0.1:4000/v1/chat/completions")

        try:
            # 1. X-Local-AI-Node: zephyrus without model header -> zephyrus/<mid>
            client._active_route_tls.current = ("local", "qwen3-8b")
            hook(httpx.Response(200, headers={"X-Local-AI-Node": "zephyrus"}, request=req))
            self.assertEqual(emitted[-1], "zephyrus/qwen3-8b")
            self.assertEqual(agent.last_served_model, "zephyrus/qwen3-8b")

            # 2. X-LiteLLM-Model-Name: legion/qwen3.6-35b-a3b (no node header) -> legion/...
            client._active_route_tls.current = ("local", "qwen3.6-35b-a3b")
            hook(httpx.Response(200, headers={"X-LiteLLM-Model-Name": "legion/qwen3.6-35b-a3b"}, request=req))
            self.assertEqual(emitted[-1], "legion/qwen3.6-35b-a3b")
            self.assertEqual(agent.last_served_model, "legion/qwen3.6-35b-a3b")

            # 3. X-Local-AI-Node: macbook-pro with unprefixed X-LiteLLM-Model-Name -> macbook-pro/<mid>
            client._active_route_tls.current = ("local", "qwen3-14b")
            hook(
                httpx.Response(
                    200,
                    headers={"X-Local-AI-Node": "macbook-pro", "X-LiteLLM-Model-Name": "qwen3-14b"},
                    request=req,
                )
            )
            self.assertEqual(emitted[-1], "macbook-pro/qwen3-14b")
            self.assertEqual(agent.last_served_model, "macbook-pro/qwen3-14b")

            # 4. X-Local-AI-Node: zephyrus with already-prefixed X-Served-Model -> keeps X-Served-Model
            client._active_route_tls.current = ("local", "qwen3-8b")
            hook(
                httpx.Response(
                    200,
                    headers={"X-Local-AI-Node": "zephyrus", "X-Served-Model": "zephyrus/qwen3-8b-instruct"},
                    request=req,
                )
            )
            self.assertEqual(emitted[-1], "zephyrus/qwen3-8b-instruct")
            self.assertEqual(agent.last_served_model, "zephyrus/qwen3-8b-instruct")

            # 5. No node or slash headers -> falls back to prov/mid
            client._active_route_tls.current = ("local", "qwen3-8b")
            hook(httpx.Response(200, headers={"X-LiteLLM-Model-Name": "qwen3-8b"}, request=req))
            self.assertEqual(emitted[-1], "local/qwen3-8b")
            self.assertEqual(agent.last_served_model, "local/qwen3-8b")
        finally:
            client._active_route_tls.current = None
            upstream.close()

    def test_classify_model_prior_does_not_mark_35b_a3b_or_31b_as_local_fast(self) -> None:
        for mid in ("qwen3.6-35b-a3b", "gemma-4-31B", "legion/qwen3.6-35b-a3b"):
            tier, _ = classify_model_prior(
                provider="local",
                model_id=mid,
                is_local=True,
                default_tier="local-balanced",
            )
            self.assertEqual(tier, "local-balanced", f"Expected {mid} to not be classified as local-fast")

        # True small models should still be local-fast
        for small_mid in ("qwen3-8b", "llama-3.2-3b", "gemma-1b-it"):
            tier, _ = classify_model_prior(
                provider="local",
                model_id=small_mid,
                is_local=True,
                default_tier="local-balanced",
            )
            self.assertEqual(tier, "local-fast", f"Expected {small_mid} to be classified as local-fast")

    def test_cloud_request_never_falls_back_to_local(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()

        # With cloud keys present, cloud chooses cloud models
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            cands, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-cloud",
            )
            self.assertTrue(cands)
            self.assertTrue(all(not c["is_local"] for c in cands))
            # EASY on cloud targets cloud-fast
            self.assertEqual(cands[0]["tier"], "cloud-fast")

        # With no eligible cloud models (missing API keys), cloud MUST return [] instead of local/qwen*
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "OPENROUTER_API_KEY": ""}, clear=False):
            cands_empty, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-cloud-empty",
            )
            self.assertEqual(cands_empty, [])

        # Even if cloud models are on cooldown, cloud MUST NOT fall back to local
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False):
            self.store.set_cooldown("groq", "llama-3.3-70b-fast", 120.0, reason="429")
            self.store.set_cooldown("openrouter", "openai/gpt-5.4", 120.0, reason="429")
            self.store.set_cooldown("openrouter", "anthropic/claude-opus-4.6", 120.0, reason="429")
            cands_cd, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-cloud-cd",
            )
            self.assertEqual(cands_cd, [])

    def test_balanced_on_auto_and_cloud_targets_cloud_balanced(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()

        # Balanced prompt (tools=True or >400 chars) on auto and cloud should target cloud-balanced
        balanced_msgs = [{"role": "user", "content": "write a helper function " * 30}]
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False),
            patch("smart_router.router._classify_with_local_fast", return_value=("BALANCED", "PUBLIC")),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            auto_cands, task_auto = router.select_candidates(
                requested_model="auto",
                messages=balanced_msgs,
                session_id="sess-bal-auto",
            )
            self.assertEqual(task_auto, "BALANCED")
            self.assertEqual(auto_cands[0]["tier"], "cloud-balanced")
            self.assertEqual(auto_cands[0]["model_id"], "openai/gpt-5.4")

            cloud_cands, task_cloud = router.select_candidates(
                requested_model="cloud",
                messages=balanced_msgs,
                session_id="sess-bal-cloud",
            )
            self.assertEqual(task_cloud, "BALANCED")
            self.assertEqual(cloud_cands[0]["tier"], "cloud-balanced")
            self.assertEqual(cloud_cands[0]["model_id"], "openai/gpt-5.4")

    def test_cloud_skips_local_fast_classifier_and_ts_net_does_not_force_local(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()

        # Requesting cloud must not invoke _classify_with_local_fast or mark private even on secret-like text
        with patch("smart_router.router._classify_with_local_fast") as mock_cls:
            task, is_priv = classify_task(
                [{"role": "user", "content": "check sk-1234567890abcdefghij12345 on server"}],
                candidates=[],
                requested_model="cloud",
            )
            mock_cls.assert_not_called()
            self.assertFalse(is_priv)
            self.assertEqual(task, "EASY")

        # Mentioning .ts.net on auto should not force local
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False),
            patch("smart_router.router._classify_with_local_fast", return_value=("BALANCED", "PUBLIC")),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            cands, _ = router.select_candidates(
                requested_model="auto",
                messages=[{"role": "user", "content": "check https://legion.tailc4d4bc.ts.net/status for me"}],
                session_id="sess-tsnet",
            )
            self.assertTrue(cands)
            self.assertFalse(cands[0]["is_local"])

    def test_unknown_explicit_model_returns_empty_instead_of_auto_fallback(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False):
            cands, task = router.select_candidates(
                requested_model="anthropic/nonexistent-claude-99",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-explicit-missing",
            )
            self.assertEqual(cands, [])
            self.assertEqual(task, "EXPLICIT")

    def test_switching_from_auto_sticky_local_to_cloud_does_not_stick_to_local(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()
        client = SmartRouterClient(store=self.store, router=router, session_id="sess-switch")

        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        mock_upstream = MagicMock()
        mock_upstream.chat.completions.create.return_value = ok_resp

        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            # Turn 1: auto -> picks local-fast/qwen3-8b (EASY & <=4096 tokens) and records sticky for (sess-switch, auto)
            client.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "hi"}],
            )
            sticky_auto = self.store.get_sticky_model("sess-switch", "auto")
            self.assertIsNotNone(sticky_auto)
            self.assertEqual(sticky_auto["provider"], "local-fast")

            # Turn 2: switch to smart_router/cloud in same session -> MUST NOT stay stuck on local-fast
            cands_cloud, _ = router.select_candidates(
                requested_model="smart_router/cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-switch",
            )
            self.assertTrue(cands_cloud)
            self.assertFalse(cands_cloud[0]["is_local"])

            client.chat.completions.create(
                model="smart_router/cloud",
                messages=[{"role": "user", "content": "hi"}],
            )
            sticky_cloud = self.store.get_sticky_model("sess-switch", "cloud")
            self.assertIsNotNone(sticky_cloud)
            self.assertEqual(sticky_cloud["provider"], "groq")

            # Explicit request must NOT overwrite sticky for auto or cloud
            client.chat.completions.create(
                model="openrouter/anthropic/claude-opus-4.6",
                messages=[{"role": "user", "content": "hi"}],
            )
            self.assertEqual(self.store.get_sticky_model("sess-switch", "auto")["provider"], "local-fast")
            self.assertEqual(self.store.get_sticky_model("sess-switch", "cloud")["provider"], "groq")

    def test_discovery_includes_registered_provider_profiles(self) -> None:
        fake_profiles = [
            SimpleNamespace(
                name="smart_router",
                display_name="Smart Router",
                base_url="smart-router://local",
                api_mode="chat_completions",
                ambient_credentials=True,
                env_vars=("HOME",),
            ),
            SimpleNamespace(
                name="agy_openai",
                display_name="Antigravity (CLI)",
                base_url="http://127.0.0.1:8089/v1",
                api_mode="chat_completions",
                ambient_credentials=True,
                env_vars=(),
            ),
            SimpleNamespace(
                name="openrouter",
                display_name="OpenRouter",
                base_url="https://openrouter.ai/api/v1",
                api_mode="chat_completions",
                ambient_credentials=False,
                env_vars=("OPENROUTER_API_KEY",),
            ),
            SimpleNamespace(
                name="anthropic",
                display_name="Anthropic",
                base_url="https://api.anthropic.com",
                api_mode="anthropic_messages",
                ambient_credentials=False,
                env_vars=("ANTHROPIC_API_KEY",),
            ),
            SimpleNamespace(
                name="unconfigured_cloud",
                display_name="Unconfigured",
                base_url="https://unconfigured.example.com/v1",
                api_mode="chat_completions",
                ambient_credentials=False,
                env_vars=("UNCONFIGURED_KEY",),
            ),
            SimpleNamespace(
                name="override_opted_in",
                display_name="Override Cloud",
                base_url="https://optedin.example.com/v1",
                api_mode="chat_completions",
                ambient_credentials=False,
                env_vars=("OPTED_IN_KEY",),
            ),
            SimpleNamespace(
                name="custom_collides",
                display_name="Custom Collides",
                base_url="http://192.168.1.50:8080/v1",
                api_mode="chat_completions",
                ambient_credentials=True,
                env_vars=(),
            ),
        ]
        fake_providers_mod = types.ModuleType("providers")
        fake_providers_mod.list_providers = lambda: fake_profiles  # type: ignore[attr-defined]

        cfg = {
            "custom_providers": [
                {"name": "Local Override", "base_url": "http://192.168.1.50:8080/v1"},
            ],
            "smart_router": {
                "overrides": {
                    "Antigravity (CLI)": {"groups": ["auto", "cloud"]},
                    "override_opted_in": {"groups": ["cloud"], "api_key_env": "CUSTOM_OPT_KEY"},
                }
            },
        }
        with (
            patch.dict(sys.modules, {"providers": fake_providers_mod}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-key", "ANTHROPIC_API_KEY": "ant-key"}, clear=False),
            patch("smart_router.discovery._load_hermes_config", return_value=cfg),
        ):
            upstreams = get_configured_upstreams()

        by_name = {u["name"]: u for u in upstreams}
        self.assertIn("agy_openai", by_name)
        self.assertFalse(by_name["agy_openai"]["is_local"])
        self.assertEqual(by_name["agy_openai"]["groups"], ["auto", "cloud"])
        self.assertIn("openrouter", by_name)
        self.assertEqual(by_name["openrouter"]["api_key_env"], "OPENROUTER_API_KEY")
        self.assertIn("override_opted_in", by_name)
        self.assertEqual(by_name["override_opted_in"]["api_key_env"], "CUSTOM_OPT_KEY")
        # custom_providers takes precedence on URL collision
        self.assertIn("local-override", by_name)
        self.assertNotIn("custom_collides", by_name)
        # Excluded profiles
        self.assertNotIn("smart_router", by_name)
        self.assertNotIn("anthropic", by_name)
        self.assertNotIn("unconfigured_cloud", by_name)

    def test_picker_catalog_and_static_models_only_expose_auto_local_cloud(self) -> None:
        import importlib.util

        registered_profiles: list[Any] = []
        fake_providers = types.ModuleType("providers")
        fake_providers_base = types.ModuleType("providers.base")

        class _FakeProviderProfile:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        fake_providers_base.ProviderProfile = _FakeProviderProfile  # type: ignore[attr-defined]
        fake_providers.register_provider = lambda prof: registered_profiles.append(prof)  # type: ignore[attr-defined]
        fake_providers.base = fake_providers_base  # type: ignore[attr-defined]

        spec = importlib.util.spec_from_file_location("smart_router.__init__", str(ROUTER_DIR / "__init__.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "smart_router"

        with patch.dict(
            sys.modules,
            {"providers": fake_providers, "providers.base": fake_providers_base},
        ):
            spec.loader.exec_module(mod)

        self.assertEqual(mod.PICKER_VIRTUAL_MODELS, ("auto", "local", "cloud"))
        self.assertEqual(len(registered_profiles), 1)
        prof = registered_profiles[0]
        self.assertEqual(prof.static_models, ("auto", "local", "cloud"))

        fake_discovery = MagicMock()
        with patch.object(mod, "get_shared_components", return_value=(self.store, fake_discovery, MagicMock())):
            self.assertEqual(mod._picker_catalog(force_refresh=True), ["auto", "local", "cloud"])
            fake_discovery.refresh_if_needed.assert_called_once_with(force=True)
            self.assertEqual(prof.fetch_models(), ["auto", "local", "cloud"])

        # Internal virtual modes like auto-private remain supported in router.py
        self.assertIn("auto-private", VIRTUAL_MODELS)
        self._seed_local_and_cloud()
        router = self._make_router()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test", "OPENROUTER_API_KEY": "or-test"}, clear=False):
            cands, _ = router.select_candidates(
                requested_model="auto-private",
                messages=[{"role": "user", "content": "hello"}],
                session_id="sess-auto-priv",
            )
            self.assertTrue(cands)
            self.assertTrue(all(c["is_local"] for c in cands))

    def test_explicit_smart_router_providers_inherit_profile_free_only_and_is_model_allowed(self) -> None:
        allowed_fn = lambda mid: mid == "openrouter/free" or mid.endswith(":free")  # noqa: E731
        or_profile = SimpleNamespace(
            name="openrouter",
            display_name="OpenRouter (Free Only)",
            base_url="https://openrouter.ai/api/v1",
            api_mode="chat_completions",
            ambient_credentials=False,
            env_vars=("OPENROUTER_API_KEY",),
            free_only=True,
            is_model_allowed=allowed_fn,
        )
        custom_pred_profile = SimpleNamespace(
            name="custom_pred",
            display_name="Custom Pred",
            base_url="https://custom.example.com/v1",
            api_mode="chat_completions",
            ambient_credentials=False,
            env_vars=("CUSTOM_PRED_KEY",),
            free_only=False,
            is_model_allowed=lambda mid: mid.startswith("allowed/"),
        )
        fake_providers = types.ModuleType("providers")
        fake_providers.list_providers = lambda: [or_profile, custom_pred_profile]  # type: ignore[attr-defined]
        fake_providers.get_provider_profile = lambda name: or_profile if name == "openrouter" else None  # type: ignore[attr-defined]

        cfg = {
            "smart_router": {
                "providers": [
                    {
                        "name": "OpenRouter",
                        "base_url": "https://openrouter.ai/api/v1",
                        "api_key_env": "OPENROUTER_API_KEY",
                    },
                    {
                        "name": "Custom Alias",
                        "base_url": "https://custom.example.com/v1",
                        "api_key_env": "CUSTOM_PRED_KEY",
                    },
                ]
            }
        }
        with (
            patch.dict(sys.modules, {"providers": fake_providers}),
            patch("smart_router.discovery._load_hermes_config", return_value=cfg),
        ):
            upstreams = get_configured_upstreams()

        by_name = {u["name"]: u for u in upstreams}
        self.assertTrue(by_name["openrouter"]["free_only"])
        self.assertIs(by_name["openrouter"]["is_model_allowed"], allowed_fn)
        # Matched via list_providers base_url even when get_provider_profile returned None
        self.assertFalse(by_name["custom-alias"]["free_only"])
        self.assertTrue(callable(by_name["custom-alias"]["is_model_allowed"]))

        # Router honors is_model_allowed from upstream config
        self.store.upsert_discovered_models(
            [
                {
                    "provider": "custom-alias",
                    "model_id": "allowed/fast",
                    "base_url": "https://custom.example.com/v1",
                    "api_key_env": "CUSTOM_PRED_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 65536,
                    "cost_prior": 0.2,
                },
                {
                    "provider": "custom-alias",
                    "model_id": "blocked/cheap",
                    "base_url": "https://custom.example.com/v1",
                    "api_key_env": "CUSTOM_PRED_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 65536,
                    "cost_prior": 0.1,
                },
            ]
        )
        router = self._make_router()
        with (
            patch.dict(os.environ, {"CUSTOM_PRED_KEY": "test-key"}, clear=False),
            patch("smart_router.router.get_configured_upstreams", return_value=upstreams),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            cloud_cands, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
            )
            self.assertEqual([c["model_id"] for c in cloud_cands], ["allowed/fast"])

            explicit_blocked, _ = router.select_candidates(
                requested_model="custom-alias/blocked/cheap",
                messages=[{"role": "user", "content": "hi"}],
            )
            self.assertEqual(explicit_blocked, [])

    def test_is_free_model_openrouter_strict_matching(self) -> None:
        self.assertTrue(is_free_model("openrouter/free", provider="openrouter"))
        self.assertTrue(is_free_model("google/gemma-3-27b-it:free", provider="openrouter"))
        self.assertTrue(is_free_model("z-ai/glm-5.3:free", base_url="https://openrouter.ai/api/v1"))
        self.assertFalse(is_free_model("google/gemini-flash-free", provider="openrouter"))
        self.assertFalse(is_free_model("openrouter/auto", provider="openrouter"))
        self.assertFalse(is_free_model("vendor/model:free-v2", base_url="https://openrouter.ai/api/v1"))

    def test_smart_router_profile_forwards_raw_reasoning_config(self) -> None:
        import importlib.util

        registered_profiles: list[Any] = []
        fake_providers = types.ModuleType("providers")
        fake_providers_base = types.ModuleType("providers.base")

        class _FakeProviderProfile:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        fake_providers_base.ProviderProfile = _FakeProviderProfile  # type: ignore[attr-defined]
        fake_providers.register_provider = lambda prof: registered_profiles.append(prof)  # type: ignore[attr-defined]
        fake_providers.base = fake_providers_base  # type: ignore[attr-defined]

        spec = importlib.util.spec_from_file_location("smart_router.__init__", str(ROUTER_DIR / "__init__.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "smart_router"
        with patch.dict(sys.modules, {"providers": fake_providers, "providers.base": fake_providers_base}):
            spec.loader.exec_module(mod)

        prof = registered_profiles[0]
        self.assertEqual(prof.build_api_kwargs_extras(reasoning_config=None), ({}, {}))
        cfg = {"enabled": False, "effort": "none", "max_tokens": 0}
        eb, tl = prof.build_api_kwargs_extras(reasoning_config=cfg)
        self.assertEqual(eb, {})
        self.assertEqual(tl, {INTERNAL_REASONING_KW: cfg})
        # Mutating returned copy must not mutate caller dict
        tl[INTERNAL_REASONING_KW]["effort"] = "high"
        self.assertEqual(cfg["effort"], "none")

    def test_provider_profile_delegation_openrouter_local_and_fallback(self) -> None:
        self._seed_local_and_cloud()
        router = self._make_router()
        client = SmartRouterClient(store=self.store, router=router, session_id="sess-reason")

        captured: list[dict[str, Any]] = []
        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        mock_upstream = MagicMock()

        def _capture_create(**kw: Any) -> Any:
            captured.append(kw)
            return ok_resp

        mock_upstream.chat.completions.create.side_effect = _capture_create

        or_calls: list[dict[str, Any]] = []

        def _or_build_extras(*, reasoning_config=None, supports_reasoning=False, model=None, base_url=None, **_ctx):
            or_calls.append({"rc": reasoning_config, "supports": supports_reasoning, "model": model, "base_url": base_url})
            if not supports_reasoning:
                return {}, {}
            return {"reasoning": {"enabled": False}}, {"extra_headers": {"x-grok-conv-id": "pin-1"}}

        or_profile = SimpleNamespace(name="openrouter", base_url="https://openrouter.ai/api/v1", build_api_kwargs_extras=_or_build_extras)
        custom_profile = SimpleNamespace(
            name="custom",
            base_url="",
            build_api_kwargs_extras=lambda *, reasoning_config=None, **_ctx: (
                {},
                {"reasoning_effort": "none"} if (reasoning_config or {}).get("enabled") is False or (reasoning_config or {}).get("effort") == "none" else {"reasoning_effort": str((reasoning_config or {}).get("effort") or "")},
            ),
        )
        ds_profile = SimpleNamespace(
            name="deepseek",
            base_url="https://api.deepseek.com/v1",
            build_api_kwargs_extras=lambda *, reasoning_config=None, **_ctx: ({"thinking": {"type": "disabled"}}, {}),
        )
        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: {"openrouter": or_profile, "custom": custom_profile}.get(name)  # type: ignore[attr-defined]
        fake_providers.profile_for_host = lambda url: ds_profile if "deepseek.com" in str(url) else None  # type: ignore[attr-defined]
        fake_providers.list_providers = lambda: [or_profile, custom_profile, ds_profile]  # type: ignore[attr-defined]

        self.store.upsert_discovered_models(
            [
                {
                    "provider": "ds-relay",
                    "model_id": "deepseek-v4-pro",
                    "base_url": "https://api.deepseek.com/v1",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "is_local": False,
                    "tier": "cloud-deep",
                    "n_ctx": 128000,
                    "cost_prior": 1.0,
                }
            ]
        )

        with (
            patch.dict(sys.modules, {"providers": fake_providers}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-k", "DEEPSEEK_API_KEY": "ds-k"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.client._query_reasoning_caps", return_value={"supports_reasoning": True}),
        ):
            # 1. OpenRouter with enabled=False normalizes to extra_body.reasoning={"effort": "none"} and pops internal kwarg
            client.chat.completions.create(
                model="openrouter/openai/gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                extra_headers={"x-custom": "1"},
                **{INTERNAL_REASONING_KW: {"enabled": False}},
            )
            self.assertNotIn(INTERNAL_REASONING_KW, captured[-1])
            self.assertNotIn("reasoning_effort", captured[-1])
            self.assertEqual(captured[-1]["extra_body"]["reasoning"], {"effort": "none"})
            self.assertEqual(captured[-1]["extra_headers"], {"x-custom": "1", "x-grok-conv-id": "pin-1"})
            self.assertEqual(or_calls[-1]["rc"], {"effort": "none"})
            self.assertTrue(or_calls[-1]["supports"])

            # 2. Local endpoint keeps custom reasoning_effort="none" AND sets chat_template_kwargs.enable_thinking=False
            client.chat.completions.create(
                model="local-fast/qwen3-8b",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"enabled": False}},
            )
            self.assertNotIn(INTERNAL_REASONING_KW, captured[-1])
            self.assertEqual(captured[-1]["reasoning_effort"], "none")
            self.assertEqual(captured[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)

            # 3. profile_for_host matches DeepSeek relay and applies provider-native thinking payload
            client.chat.completions.create(
                model="ds-relay/deepseek-v4-pro",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"effort": "none"}},
            )
            self.assertNotIn(INTERNAL_REASONING_KW, captured[-1])
            self.assertNotIn("reasoning_effort", captured[-1])
            self.assertEqual(captured[-1]["extra_body"]["thinking"], {"type": "disabled"})

        # 4. OpenRouter supports_reasoning=False omits reasoning extra_body
        with (
            patch.dict(sys.modules, {"providers": fake_providers}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-k"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.client._query_reasoning_caps", return_value={"supports_reasoning": False}),
        ):
            client.chat.completions.create(
                model="openrouter/openai/gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"effort": "none"}},
            )
            self.assertNotIn("extra_body", captured[-1])

        # 5. Safe fallback when providers module is unavailable
        with (
            patch.dict(sys.modules, {"providers": None}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-k"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.client._query_reasoning_caps", return_value=None),
        ):
            client.chat.completions.create(
                model="openrouter/openai/gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"effort": "none"}},
            )
            self.assertEqual(captured[-1]["extra_body"]["reasoning"], {"effort": "none"})
            client.chat.completions.create(
                model="local-fast/qwen3-8b",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"effort": "none"}},
            )
            self.assertEqual(captured[-1]["reasoning_effort"], "none")
            self.assertEqual(captured[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)

    def test_store_reasoning_mandatory_migration_and_discovery(self) -> None:
        import sqlite3

        legacy_db = Path(self.tmpdir.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE models (
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                base_url TEXT NOT NULL,
                api_key_env TEXT NOT NULL DEFAULT '',
                is_local INTEGER NOT NULL DEFAULT 0,
                tier TEXT NOT NULL DEFAULT 'cloud-balanced',
                n_ctx INTEGER NOT NULL DEFAULT 0,
                cost_prior REAL NOT NULL DEFAULT 1.0,
                score REAL NOT NULL DEFAULT 0.80,
                total_calls INTEGER NOT NULL DEFAULT 0,
                success_calls INTEGER NOT NULL DEFAULT 0,
                tool_failures INTEGER NOT NULL DEFAULT 0,
                errors_429 INTEGER NOT NULL DEFAULT 0,
                errors_5xx INTEGER NOT NULL DEFAULT 0,
                cooldown_until REAL NOT NULL DEFAULT 0.0,
                cooldown_reason TEXT NOT NULL DEFAULT '',
                last_seen_at REAL NOT NULL DEFAULT 0.0,
                discovered_at REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (provider, model_id)
            )
            """
        )
        conn.commit()
        conn.close()

        migrated = RouterStore(legacy_db)
        try:
            cols = {row[1] for row in migrated._conn.execute("PRAGMA table_info(models)").fetchall()}
            self.assertIn("reasoning_mandatory", cols)
            self.assertIn("routing_group", cols)

            parsed = _parse_models_payload(
                {
                    "data": [
                        {"id": "vendor/mandatory-model:free", "reasoning": {"mandatory": True}},
                        {"id": "vendor/optional-model:free", "reasoning": {"mandatory": False}},
                    ]
                },
                {"name": "openrouter", "base_url": "https://openrouter.ai/api/v1", "is_local": False, "free_only": True},
            )
            migrated.upsert_discovered_models(parsed)
            by_id = {m["model_id"]: m for m in migrated.list_models()}
            self.assertEqual(by_id["vendor/mandatory-model:free"]["reasoning_mandatory"], 1)
            self.assertEqual(by_id["vendor/optional-model:free"]["reasoning_mandatory"], 0)

            # Dynamic flag persists across rediscovery when catalog omits mandatory=True
            migrated.set_reasoning_mandatory("openrouter", "vendor/optional-model:free", True)
            migrated.upsert_discovered_models(parsed)
            by_id2 = {m["model_id"]: m for m in migrated.list_models()}
            self.assertEqual(by_id2["vendor/optional-model:free"]["reasoning_mandatory"], 1)
        finally:
            migrated._conn.close()

    def test_reasoning_mandatory_400_learning_and_router_deprioritization(self) -> None:
        self.store.upsert_discovered_models(
            [
                {
                    "provider": "openrouter",
                    "model_id": "vendor/must-think:free",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 128000,
                    "cost_prior": 0.1,
                },
                {
                    "provider": "openrouter",
                    "model_id": "vendor/can-disable:free",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 128000,
                    "cost_prior": 0.2,
                },
            ]
        )
        router = self._make_router()
        client = SmartRouterClient(store=self.store, router=router, session_id="sess-mand")

        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        err_400 = openai.BadRequestError(
            "Reasoning is mandatory for this endpoint and cannot be disabled",
            response=httpx.Response(400, request=req),
            body=None,
        )
        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        mock_upstream = MagicMock()
        mock_upstream.chat.completions.create.side_effect = [err_400, ok_resp]

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-k"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.client._lookup_upstream_profile", return_value=None),
            patch("smart_router.client._query_reasoning_caps", return_value=None),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            resp = client.chat.completions.create(
                model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"enabled": False}},
            )
            self.assertEqual(resp.choices[0].message.content, "ok")

            # Verify DB persisted reasoning_mandatory=1 on the failing model only
            by_id = {m["model_id"]: m for m in self.store.list_models()}
            self.assertEqual(by_id["vendor/must-think:free"]["reasoning_mandatory"], 1)
            self.assertEqual(by_id["vendor/can-disable:free"]["reasoning_mandatory"], 0)

            # Even if sticky points to the mandatory model, reasoning_disabled=True skips it
            self.store.set_sticky_model("sess-mand", "EASY", "openrouter", "vendor/must-think:free", requested_model="cloud")
            cands_off, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-mand",
                reasoning_disabled=True,
            )
            self.assertEqual([c["model_id"] for c in cands_off], ["vendor/can-disable:free"])

            # When reasoning is enabled, mandatory model is still eligible
            cands_on, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-mand",
                reasoning_disabled=False,
            )
            self.assertEqual(cands_on[0]["model_id"], "vendor/must-think:free")

            # When ALL eligible models are mandatory, keep them as last-resort fallback
            self.store.set_reasoning_mandatory("openrouter", "vendor/can-disable:free", True)
            cands_fallback, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-mand",
                reasoning_disabled=True,
            )
            self.assertEqual(len(cands_fallback), 2)

    def test_metadata_driven_non_chat_filtering(self) -> None:
        payload = {
            "data": [
                # Filtered: output_modalities without text
                {"id": "vendor/image-gen:free", "architecture": {"output_modalities": ["image"]}},
                {"id": "vendor/audio-tts:free", "architecture": {"output_modalities": ["audio", "waveform"]}},
                # Filtered: endpoints without /chat/completions
                {"id": "vendor/embed-only:free", "endpoints": ["/v1/embeddings", "/v1/rerank"]},
                # Filtered: tool-only supported_parameters
                {"id": "scaledown/toolcall:free", "supported_parameters": ["tools", "tool_choice"]},
                {"id": "vendor/tools-only:free", "supported_parameters": ["TOOLS"]},
                # Kept: normal models and empty/missing metadata
                {"id": "vendor/chat-basic:free"},
                {"id": "vendor/chat-empty-meta:free", "architecture": {"output_modalities": []}, "endpoints": [], "supported_parameters": []},
                {"id": "vendor/chat-multimodal:free", "architecture": {"output_modalities": ["TEXT", "image"]}},
                {"id": "vendor/chat-endpoint:free", "endpoints": ["/v1/completions", "/api/v1/CHAT/COMPLETIONS"]},
                {"id": "vendor/chat-params:free", "supported_parameters": ["tools", "tool_choice", "temperature"]},
                {"id": "vendor/chat-max-tokens:free", "supported_parameters": ["max_tokens"]},
            ],
            "models": [
                {"name": "ollama/embed-only", "architecture": {"output_modalities": ["embedding"]}},
                {"name": "ollama/chat-ok", "architecture": {"output_modalities": ["text"]}},
            ],
        }
        parsed = _parse_models_payload(
            payload,
            {"name": "openrouter", "base_url": "https://openrouter.ai/api/v1", "is_local": False},
        )
        ids = [m["model_id"] for m in parsed]
        self.assertEqual(
            ids,
            [
                "vendor/chat-basic:free",
                "vendor/chat-empty-meta:free",
                "vendor/chat-multimodal:free",
                "vendor/chat-endpoint:free",
                "vendor/chat-params:free",
                "vendor/chat-max-tokens:free",
                "ollama/chat-ok",
            ],
        )

    def test_exclude_models_global_per_provider_regex_and_invalid_fallback(self) -> None:
        cfg = {
            "custom_providers": [
                {"name": "Local Node", "base_url": "http://127.0.0.1:8080/v1"},
            ],
            "smart_router": {
                "exclude_models": [r"guard$", r"whisper"],
                "providers": [
                    {
                        "name": "OpenRouter",
                        "base_url": "https://openrouter.ai/api/v1",
                        "api_key_env": "OPENROUTER_API_KEY",
                        "exclude_models": [r"^scaledown/"],
                    },
                ],
                "overrides": {
                    "OpenRouter": {"exclude_models": [r"preview-\d+"]},
                    "Local Node": {"exclude_models": [r"embed"]},
                },
            },
        }
        with (
            patch.dict(sys.modules, {"providers": None}),
            patch("smart_router.discovery._load_hermes_config", return_value=cfg),
        ):
            upstreams = get_configured_upstreams()

        by_name = {u["name"]: u for u in upstreams}
        self.assertEqual(by_name["local-node"]["exclude_models"], [r"guard$", r"whisper", r"embed"])
        self.assertEqual(
            by_name["openrouter"]["exclude_models"],
            [r"guard$", r"whisper", r"^scaledown/", r"preview-\d+"],
        )

        # Seed a stale excluded model so we verify refresh pruning clears it
        self.store.upsert_discovered_models(
            [
                {
                    "provider": "openrouter",
                    "model_id": "scaledown/old-tool:free",
                    "base_url": "https://openrouter.ai/api/v1",
                    "is_local": False,
                    "tier": "cloud-balanced",
                    "n_ctx": 65536,
                    "cost_prior": 0.1,
                }
            ]
        )

        or_up = dict(by_name["openrouter"])
        or_up["exclude_models"] = [*or_up["exclude_models"], "[broken"]
        payload = {
            "data": [
                {"id": "vendor/Llama-Guard"},
                {"id": "openai/whisper-large"},
                {"id": "scaledown/old-tool:free"},
                {"id": "vendor/model-preview-05"},
                {"id": "vendor/[BROKEN-model:free"},
                {"id": "vendor/keep-me:free"},
            ]
        }
        with self.assertLogs("smart_router.discovery", level="WARNING") as cm:
            parsed = _parse_models_payload(payload, or_up)

        self.assertEqual([m["model_id"] for m in parsed], ["vendor/keep-me:free"])
        self.assertTrue(any("[broken" in msg for msg in cm.output))
        self.assertEqual(sum("[broken" in msg for msg in cm.output), 1)

        # Upserting refreshed discovery output prunes the stale excluded model
        self.store.upsert_discovered_models(parsed)
        self.assertEqual([m["model_id"] for m in self.store.list_models()], ["vendor/keep-me:free"])

    def test_sticky_session_invalidated_on_thinking_mode_toggle(self) -> None:
        import sqlite3

        # Verify ALTER TABLE migration for existing session_sticky table without reasoning_disabled
        legacy_db = Path(self.tmpdir.name) / "legacy_sticky.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE session_sticky (
                session_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL DEFAULT 'BALANCED',
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                consecutive_tool_failures INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        conn.commit()
        conn.close()

        migrated = RouterStore(legacy_db)
        try:
            sticky_cols = {row[1] for row in migrated._conn.execute("PRAGMA table_info(session_sticky)").fetchall()}
            self.assertIn("reasoning_disabled", sticky_cols)
        finally:
            migrated._conn.close()

        self.store.upsert_discovered_models(
            [
                {
                    "provider": "openrouter",
                    "model_id": "vendor/default-best:free",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 128000,
                    "cost_prior": 0.1,
                },
                {
                    "provider": "openrouter",
                    "model_id": "vendor/pinned-other:free",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "is_local": False,
                    "tier": "cloud-fast",
                    "n_ctx": 128000,
                    "cost_prior": 0.5,
                },
            ]
        )
        router = self._make_router()
        client = SmartRouterClient(store=self.store, router=router, session_id="sess-think")
        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        mock_upstream = MagicMock()
        mock_upstream.chat.completions.create.return_value = ok_resp

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-k"}, clear=False),
            patch.object(client, "_get_upstream_client", return_value=mock_upstream),
            patch("smart_router.client._lookup_upstream_profile", return_value=None),
            patch("smart_router.client._query_reasoning_caps", return_value=None),
            patch("smart_router.router.random.random", return_value=0.99),
        ):
            # Pin vendor/pinned-other:free with reasoning_disabled=False
            self.store.set_sticky_model(
                "sess-think",
                "EASY",
                "openrouter",
                "vendor/pinned-other:free",
                requested_model="cloud",
                reasoning_disabled=False,
            )
            self.assertEqual(self.store.get_sticky_model("sess-think", "cloud")["reasoning_disabled"], 0)

            # Same mode (False) honors sticky pin
            cands_same_on, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-think",
                reasoning_disabled=False,
            )
            self.assertEqual(cands_same_on[0]["model_id"], "vendor/pinned-other:free")

            # Toggle False -> True invalidates sticky pin and re-routes to default best
            cands_flip_off, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-think",
                reasoning_disabled=True,
            )
            self.assertEqual(cands_flip_off[0]["model_id"], "vendor/default-best:free")

            # Client dispatch with reasoning_disabled=True persists reasoning_disabled=1
            client.chat.completions.create(
                model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                **{INTERNAL_REASONING_KW: {"enabled": False}},
            )
            sticky_off = self.store.get_sticky_model("sess-think", "cloud")
            self.assertEqual(sticky_off["model_id"], "vendor/default-best:free")
            self.assertEqual(sticky_off["reasoning_disabled"], 1)

            # Pin vendor/pinned-other:free with reasoning_disabled=True and test True -> False flip
            self.store.set_sticky_model(
                "sess-think",
                "EASY",
                "openrouter",
                "vendor/pinned-other:free",
                requested_model="cloud",
                reasoning_disabled=True,
            )
            self.assertEqual(self.store.get_sticky_model("sess-think", "cloud")["reasoning_disabled"], 1)

            cands_same_off, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-think",
                reasoning_disabled=True,
            )
            self.assertEqual(cands_same_off[0]["model_id"], "vendor/pinned-other:free")

            cands_flip_on, _ = router.select_candidates(
                requested_model="cloud",
                messages=[{"role": "user", "content": "hi"}],
                session_id="sess-think",
                reasoning_disabled=False,
            )
            self.assertEqual(cands_flip_on[0]["model_id"], "vendor/default-best:free")


if __name__ == "__main__":
    unittest.main()
