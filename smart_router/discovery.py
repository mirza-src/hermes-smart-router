"""Dynamic model discovery and zero-list tier/cost classification."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml

from .store import RouterStore

logger = logging.getLogger(__name__)

DEFAULT_DISCOVERY_TTL_S = 600.0  # 10 minutes

# Default upstream endpoints matching the Tailnet + cloud setup; overridden/extended by config.yaml
DEFAULT_UPSTREAM_PROVIDERS: list[dict[str, Any]] = [
    {
        "name": "local-fast",
        "base_url": "http://zephyrus:8083/v1",
        "api_key_env": "",
        "is_local": True,
        "default_tier": "local-fast",
        "default_n_ctx": 65536,
    },
    {
        "name": "local-balanced",
        "base_url": "http://legion:8081/v1",
        "api_key_env": "",
        "is_local": True,
        "default_tier": "local-balanced",
        "default_n_ctx": 131072,
    },
    {
        "name": "local-deep",
        "base_url": "http://macbook-pro:8082/v1",
        "api_key_env": "",
        "is_local": True,
        "default_tier": "local-deep",
        "default_n_ctx": 131072,
    },
    {
        "name": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "is_local": False,
        "default_tier": "cloud-fast",
        "default_n_ctx": 131072,
    },
    {
        "name": "nararouter",
        "base_url": "https://router.bynara.id/v1",
        "api_key_env": "NARAROUTER_API_KEY",
        "is_local": False,
        "default_tier": "cloud-balanced",
        "default_n_ctx": 131072,
    },
    {
        "name": "zenmux",
        "base_url": "https://zenmux.ai/api/v1",
        "api_key_env": "ZENMUX_API_KEY",
        "is_local": False,
        "default_tier": "cloud-balanced",
        "default_n_ctx": 131072,
    },
    {
        "name": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "is_local": False,
        "default_tier": "cloud-balanced",
        "default_n_ctx": 131072,
    },
    {
        "name": "tokenrouter",
        "base_url": "https://api.tokenrouter.com/v1",
        "api_key_env": "TOKENROUTER_API_KEY",
        "is_local": False,
        "default_tier": "cloud-balanced",
        "default_n_ctx": 131072,
    },
    {
        "name": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "is_local": False,
        "default_tier": "cloud-deep",
        "default_n_ctx": 1048576,
    },
]

_FAST_RE = re.compile(r"(flash|mini|haiku|nano|lite|8b|9b|7b|4b|3b|2b|1b|instant|fast)", re.IGNORECASE)
_DEEP_RE = re.compile(r"(opus|pro|ultra|deep|neon|carbon|70b|72b|120b|405b|550b|r1|reasoning|o1|o3|o4)", re.IGNORECASE)
_FREE_RE = re.compile(r"(:free|-free$)", re.IGNORECASE)


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


def load_router_config() -> dict[str, Any]:
    cfg_path = _hermes_home() / "config.yaml"
    if not cfg_path.exists():
        return {}
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return data.get("smart_router") or {}
    except Exception:
        logger.debug("Failed to read smart_router config", exc_info=True)
        return {}


def get_configured_upstreams() -> list[dict[str, Any]]:
    cfg_path = _hermes_home() / "config.yaml"
    data: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}
    sr_cfg = data.get("smart_router") or {}
    custom_sr = sr_cfg.get("providers")
    if isinstance(custom_sr, list) and custom_sr:
        return [dict(p) for p in custom_sr if isinstance(p, dict) and p.get("base_url")]

    upstreams = [dict(p) for p in DEFAULT_UPSTREAM_PROVIDERS]
    seen_urls = {u["base_url"].rstrip("/").lower() for u in upstreams}
    for cp in data.get("custom_providers") or []:
        if not isinstance(cp, dict):
            continue
        url = str(cp.get("base_url") or cp.get("url") or "").strip().rstrip("/")
        name = str(cp.get("name") or "").strip()
        if not url or not name or url.lower() in seen_urls:
            continue
        seen_urls.add(url.lower())
        upstreams.append(
            {
                "name": name.lower().replace(" ", "-"),
                "base_url": url,
                "api_key_env": str(cp.get("key_env") or "").strip(),
                "is_local": _is_local_url(url),
                "default_tier": "local-balanced" if _is_local_url(url) else "cloud-balanced",
                "default_n_ctx": 65536,
            }
        )
    return upstreams


def _is_local_url(base_url: str) -> bool:
    low = base_url.lower()
    return any(h in low for h in ("127.0.0.1", "localhost", "::1", "zephyrus", "legion", "macbook-pro", ".ts.net"))


def classify_model_prior(
    *,
    provider: str,
    model_id: str,
    is_local: bool,
    default_tier: str,
    pricing: Optional[dict[str, Any]] = None,
) -> tuple[str, float]:
    """Infer initial tier and cost_prior from endpoint locality, pricing metadata, and name."""
    if is_local:
        if "fast" in provider or _FAST_RE.search(model_id):
            return ("local-fast" if "fast" in default_tier or _FAST_RE.search(model_id) else default_tier, 0.01)
        if "deep" in provider or "deep" in default_tier:
            return ("local-deep", 0.03)
        return (default_tier if default_tier.startswith("local-") else "local-balanced", 0.02)

    # Cloud model cost_prior
    cost_prior = 1.0
    if pricing and isinstance(pricing, dict):
        try:
            prompt_p = float(pricing.get("prompt") or 0.0)
            comp_p = float(pricing.get("completion") or 0.0)
            total_p = prompt_p + comp_p
            if total_p == 0.0:
                cost_prior = 0.1
            else:
                cost_prior = max(0.15, min(10.0, total_p * 1_000_000.0))
        except (TypeError, ValueError):
            pass

    if _FREE_RE.search(model_id):
        cost_prior = min(cost_prior, 0.1)

    if _FAST_RE.search(model_id) and not _DEEP_RE.search(model_id):
        return ("cloud-fast", min(cost_prior, 0.3))
    if _DEEP_RE.search(model_id):
        return ("cloud-deep", max(cost_prior, 1.5) if not _FREE_RE.search(model_id) else 0.25)
    return (default_tier if default_tier.startswith("cloud-") else "cloud-balanced", cost_prior)


def _parse_models_payload(payload: Any, upstream: dict[str, Any]) -> list[dict[str, Any]]:
    provider = str(upstream["name"])
    base_url = str(upstream["base_url"]).rstrip("/")
    api_key_env = str(upstream.get("api_key_env") or "")
    is_local = bool(upstream.get("is_local") or _is_local_url(base_url))
    default_tier = str(upstream.get("default_tier") or ("local-balanced" if is_local else "cloud-balanced"))
    default_n_ctx = int(upstream.get("default_n_ctx") or 32768)

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # OpenAI /v1/models format: {"data": [{"id": ..., "meta": {"n_ctx": ...}, "pricing": ...}]}
    raw_data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(raw_data, list):
        for entry in raw_data:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "").strip()
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            n_ctx = (
                meta.get("n_ctx")
                or entry.get("context_length")
                or entry.get("max_model_len")
                or entry.get("input_token_limit")
                or default_n_ctx
            )
            try:
                n_ctx_int = int(n_ctx)
            except (TypeError, ValueError):
                n_ctx_int = default_n_ctx
            tier, cost_prior = classify_model_prior(
                provider=provider,
                model_id=mid,
                is_local=is_local,
                default_tier=default_tier,
                pricing=entry.get("pricing"),
            )
            items.append(
                {
                    "provider": provider,
                    "model_id": mid,
                    "display_name": f"{provider}/{mid}",
                    "base_url": base_url,
                    "api_key_env": api_key_env,
                    "is_local": is_local,
                    "tier": tier,
                    "n_ctx": n_ctx_int,
                    "cost_prior": cost_prior,
                }
            )

    # llama.cpp / Ollama fallback: {"models": [{"name": ..., "model": ...}]}
    raw_models = payload.get("models") if isinstance(payload, dict) else None
    if isinstance(raw_models, list):
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or entry.get("model") or entry.get("name") or "").strip()
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            tier, cost_prior = classify_model_prior(
                provider=provider,
                model_id=mid,
                is_local=is_local,
                default_tier=default_tier,
            )
            items.append(
                {
                    "provider": provider,
                    "model_id": mid,
                    "display_name": f"{provider}/{mid}",
                    "base_url": base_url,
                    "api_key_env": api_key_env,
                    "is_local": is_local,
                    "tier": tier,
                    "n_ctx": default_n_ctx,
                    "cost_prior": cost_prior,
                }
            )

    return items


class ModelDiscovery:
    """Queries configured upstream /models endpoints on startup and on a TTL cache."""

    def __init__(self, store: RouterStore, *, ttl_seconds: Optional[float] = None) -> None:
        self.store = store
        cfg = load_router_config()
        self.ttl_seconds = float(ttl_seconds or cfg.get("discovery_ttl_seconds") or DEFAULT_DISCOVERY_TTL_S)
        self._lock = threading.Lock()
        self._last_refresh_at = 0.0

    def refresh_if_needed(self, *, force: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            if not force and (now - self._last_refresh_at) < self.ttl_seconds:
                cached = self.store.list_models()
                if cached:
                    return cached

        upstreams = get_configured_upstreams()
        discovered: list[dict[str, Any]] = []

        for up in upstreams:
            key_env = str(up.get("api_key_env") or "").strip()
            api_key = os.environ.get(key_env, "").strip() if key_env else ""
            is_local = bool(up.get("is_local") or _is_local_url(str(up.get("base_url") or "")))
            if key_env and not api_key and not is_local:
                # Skip cloud providers whose API key is not configured in the environment
                continue

            base_url = str(up["base_url"]).rstrip("/")
            models_url = f"{base_url}/models" if base_url.endswith("/v1") or base_url.endswith("/openai") else f"{base_url}/v1/models"
            headers = {"Accept": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            try:
                with httpx.Client(timeout=2.5) as client:
                    resp = client.get(models_url, headers=headers)
                if 200 <= resp.status_code < 300:
                    parsed = _parse_models_payload(resp.json(), up)
                    # Cap huge catalogs (e.g. OpenRouter returns 300+ models) to keep picker & DB snappy,
                    # keeping all free/fast/deep models and top 40 overall per cloud provider
                    if not is_local and len(parsed) > 40:
                        parsed.sort(key=lambda m: (m["cost_prior"], m["model_id"]))
                        parsed = parsed[:40]
                    discovered.extend(parsed)
                else:
                    logger.debug("Discovery %s -> HTTP %s", models_url, resp.status_code)
            except Exception as exc:
                logger.debug("Discovery %s failed: %s", models_url, exc)

        if discovered:
            self.store.upsert_discovered_models(discovered)
        with self._lock:
            self._last_refresh_at = time.time()
        return self.store.list_models()
