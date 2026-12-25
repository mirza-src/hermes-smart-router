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

ROOT_DIR = Path(__file__).resolve().parents[1]
ROUTER_DIR = ROOT_DIR / "smart_router"

if "smart_router" not in sys.modules:
    _pkg = types.ModuleType("smart_router")
    _pkg.__path__ = [str(ROUTER_DIR)]
    sys.modules["smart_router"] = _pkg

from smart_router.client import SmartRouterClient
from smart_router.discovery import classify_model_prior, get_configured_upstreams, is_free_model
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


if __name__ == "__main__":
    unittest.main()
