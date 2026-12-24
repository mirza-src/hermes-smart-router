"""SmartRouter model-provider plugin for Hermes Agent."""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

from providers import register_provider
from providers.base import ProviderProfile

from .client import SmartRouterClient
from .discovery import ModelDiscovery
from .router import VIRTUAL_MODELS, SmartRouter
from .store import RouterStore

logger = logging.getLogger(__name__)

_SHARED_LOCK = threading.Lock()
_SHARED_STORE: Optional[RouterStore] = None
_SHARED_DISCOVERY: Optional[ModelDiscovery] = None
_SHARED_ROUTER: Optional[SmartRouter] = None


def get_shared_components() -> tuple[RouterStore, ModelDiscovery, SmartRouter]:
    global _SHARED_STORE, _SHARED_DISCOVERY, _SHARED_ROUTER
    with _SHARED_LOCK:
        if _SHARED_STORE is None:
            _SHARED_STORE = RouterStore()
            _SHARED_DISCOVERY = ModelDiscovery(_SHARED_STORE)
            _SHARED_ROUTER = SmartRouter(_SHARED_STORE, _SHARED_DISCOVERY)
        return _SHARED_STORE, _SHARED_DISCOVERY, _SHARED_ROUTER  # type: ignore[return-value]


PICKER_VIRTUAL_MODELS = ("auto", "local", "cloud")


def _picker_catalog(force_refresh: bool = False) -> list[str]:
    _, discovery, _ = get_shared_components()
    # Keep discovery DB warm in the background, but expose only the 3 top-level smart modes in the picker;
    # individual providers/models appear under their own native/custom_providers/Local entries.
    discovery.refresh_if_needed(force=bool(force_refresh))
    return list(PICKER_VIRTUAL_MODELS)


class SmartRouterProfile(ProviderProfile):
    """Dynamic self-improving model router provider profile."""

    def resolve_api_key_secret(self) -> tuple[str, str] | None:
        return ("smart-router", "SMART_ROUTER")

    def create_client(self, **client_kwargs: Any) -> Any:
        import inspect
        import weakref

        store, _, router = get_shared_components()
        timeout = float(client_kwargs.get("timeout") or 120.0)
        session_id = str(client_kwargs.get("session_id") or "")
        agent_ref = None
        try:
            frame = inspect.currentframe()
            while frame is not None:
                ag = frame.f_locals.get("agent")
                if ag is not None and hasattr(ag, "model") and hasattr(ag, "provider"):
                    agent_ref = weakref.ref(ag)
                    break
                frame = frame.f_back
        except Exception:
            pass
        return SmartRouterClient(store=store, router=router, session_id=session_id, timeout=timeout, agent_ref=agent_ref)

    def fetch_models(self, base_url: Optional[str] = None, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        return _picker_catalog(bool(kwargs.get("force")))


def _local_picker_catalog(force_refresh: bool = False) -> list[str]:
    _, discovery, _ = get_shared_components()
    discovered = discovery.refresh_if_needed(force=bool(force_refresh))
    models: list[str] = []
    for m in discovered:
        if m.get("is_local") and m["model_id"] not in models:
            models.append(m["model_id"])
    return models


class LocalTailnetProfile(ProviderProfile):
    """Single unified Local provider aggregating all Tailnet GPU endpoints."""

    def resolve_api_key_secret(self) -> tuple[str, str] | None:
        return ("local", "LOCAL")

    def create_client(self, **client_kwargs: Any) -> Any:
        import inspect
        import weakref

        store, _, router = get_shared_components()
        timeout = float(client_kwargs.get("timeout") or 120.0)
        session_id = str(client_kwargs.get("session_id") or "")
        agent_ref = None
        try:
            frame = inspect.currentframe()
            while frame is not None:
                ag = frame.f_locals.get("agent")
                if ag is not None and hasattr(ag, "model") and hasattr(ag, "provider"):
                    agent_ref = weakref.ref(ag)
                    break
                frame = frame.f_back
        except Exception:
            pass
        return SmartRouterClient(store=store, router=router, session_id=session_id, timeout=timeout, agent_ref=agent_ref)

    def fetch_models(self, base_url: Optional[str] = None, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        return _local_picker_catalog(bool(kwargs.get("force")))


register_provider(
    SmartRouterProfile(
        name="smart_router",
        aliases=("smart-router",),
        display_name="Smart Router",
        description="Self-improving dynamic router across local Tailnet & cloud providers",
        api_mode="chat_completions",
        auth_type="api_key",
        env_vars=("HOME",),
        supports_streaming=True,
        ambient_credentials=True,
        base_url="smart-router://local",
        supports_health_check=False,
        default_aux_model="local-fast",
        static_models=PICKER_VIRTUAL_MODELS,
        picker_catalog=_picker_catalog,
        relay_aware_catalog=True,
    )
)

register_provider(
    LocalTailnetProfile(
        name="tailnet_local",
        aliases=("local-tailnet",),
        display_name="Local",
        description="Local Tailnet GPUs (zephyrus, legion, macbook-pro)",
        api_mode="chat_completions",
        auth_type="api_key",
        env_vars=("HOME",),
        supports_streaming=True,
        ambient_credentials=True,
        base_url="smart-router://local-only",
        supports_health_check=False,
        default_aux_model="local-fast",
        picker_catalog=_local_picker_catalog,
        relay_aware_catalog=True,
    )
)
