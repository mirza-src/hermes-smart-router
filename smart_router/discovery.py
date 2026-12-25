"""Dynamic model discovery and config-driven locality/group classification."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import yaml

from .store import RouterStore

logger = logging.getLogger(__name__)

DEFAULT_DISCOVERY_TTL_S = 600.0  # 10 minutes
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")

_FAST_RE = re.compile(
    r"(flash|mini|haiku|nano|lite|instant|fast|(?<![0-9a-zA-Z])(?:1b|2b|3b|4b|7b|8b|9b)(?![0-9a-zA-Z]))",
    re.IGNORECASE,
)
_DEEP_RE = re.compile(r"(opus|pro|ultra|deep|neon|carbon|70b|72b|120b|405b|550b|r1|reasoning|o1|o3|o4)", re.IGNORECASE)
_FREE_RE = re.compile(r"(:free|-free$)", re.IGNORECASE)


_TOOL_ONLY_PARAMS = frozenset({"tools", "tool_choice"})


def _normalize_patterns(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        pat = str(item).strip()
        if pat and pat not in seen:
            seen.add(pat)
            out.append(pat)
    return out


def _compile_exclude_patterns(patterns: Any) -> list[tuple[str, Optional[re.Pattern[str]]]]:
    compiled: list[tuple[str, Optional[re.Pattern[str]]]] = []
    for pat in _normalize_patterns(patterns):
        try:
            compiled.append((pat, re.compile(pat, re.IGNORECASE)))
        except re.error as exc:
            logger.warning("Invalid exclude_models regex %r (%s); falling back to substring match", pat, exc)
            compiled.append((pat, None))
    return compiled


def _matches_exclude_patterns(model_id: str, compiled: list[tuple[str, Optional[re.Pattern[str]]]]) -> bool:
    if not compiled:
        return False
    mid = str(model_id or "")
    mid_low = mid.lower()
    for pat, regex in compiled:
        if regex is not None:
            if regex.search(mid):
                return True
        elif pat.lower() in mid_low:
            return True
    return False


def is_model_excluded(model_id: str, patterns: Any) -> bool:
    """Return True if model_id matches any exclude_models regex (substring fallback on invalid regex)."""
    return _matches_exclude_patterns(model_id, _compile_exclude_patterns(patterns))


def _is_chat_capable_model(entry: dict[str, Any]) -> bool:
    """Filter out non-chat models using structured catalog metadata when present."""
    arch = entry.get("architecture")
    if isinstance(arch, dict):
        out_mods = arch.get("output_modalities")
        if isinstance(out_mods, list) and out_mods:
            if not any(str(m).strip().lower() == "text" for m in out_mods):
                return False

    endpoints = entry.get("endpoints")
    if isinstance(endpoints, list) and endpoints:
        if not any(str(ep).strip().lower().rstrip("/").endswith("/chat/completions") for ep in endpoints):
            return False

    supported_params = entry.get("supported_parameters")
    if isinstance(supported_params, list) and supported_params:
        params = {str(p).strip().lower() for p in supported_params}
        if params <= _TOOL_ONLY_PARAMS:
            return False

    return True


def is_free_model(model_id: str, *, base_url: str = "", provider: str = "") -> bool:
    """Return True if a model ID is explicitly free.

    For OpenRouter, strictly allow only ``:free`` models and ``openrouter/free``
    so ambiguous or zero-priced aliases cannot accidentally bill credits.
    """
    mid = str(model_id or "").strip().lower()
    if not mid:
        return False
    prov = str(provider or "").strip().lower()
    url = str(base_url or "").strip().lower()
    if prov == "openrouter" or "openrouter.ai" in url:
        return mid == "openrouter/free" or mid.endswith(":free")
    return mid == "openrouter/free" or mid.endswith(":free") or bool(_FREE_RE.search(mid))


def is_upstream_model_allowed(
    model_id: str,
    *,
    base_url: str = "",
    provider: str = "",
    free_only: bool = False,
    is_model_allowed: Any = None,
) -> bool:
    """Return True when a model satisfies the upstream's predicate or free_only policy."""
    if callable(is_model_allowed):
        return bool(is_model_allowed(model_id))
    if free_only:
        return is_free_model(model_id, base_url=base_url, provider=provider)
    return True


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


def _slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "-")


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml_with_includes(cfg_path: Path, _seen: Optional[set[Path]] = None) -> dict[str, Any]:
    resolved = cfg_path.resolve()
    seen = set() if _seen is None else _seen
    if resolved in seen or not resolved.exists():
        return {}
    seen.add(resolved)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return {}
    inc = raw.pop("include", None)
    if not inc:
        return raw
    includes = [inc] if isinstance(inc, str) else list(inc) if isinstance(inc, list) else []
    base: dict[str, Any] = {}
    for rel in includes:
        if not isinstance(rel, str) or not rel.strip():
            continue
        inc_path = (resolved.parent / rel.strip()).resolve()
        base = _deep_merge_dicts(base, _load_yaml_with_includes(inc_path, seen))
    return _deep_merge_dicts(base, raw)


def _load_hermes_config() -> dict[str, Any]:
    cfg_path = _hermes_home() / "config.yaml"
    if not cfg_path.exists():
        return {}
    try:
        return _load_yaml_with_includes(cfg_path)
    except Exception:
        logger.debug("Failed to read Hermes config.yaml", exc_info=True)
        return {}


def load_router_config() -> dict[str, Any]:
    return _load_hermes_config().get("smart_router") or {}


def _is_local_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv4Address) and addr in _TAILSCALE_CGNAT:
        return True
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def _is_local_url(base_url: str, *, local_hosts: Optional[list[str]] = None) -> bool:
    """Detect whether a provider URL points to a local/loopback/LAN/Tailnet host."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False

    # Configured host/suffix allowlist
    for entry in local_hosts or []:
        pat = str(entry).strip().lower().rstrip(".")
        if not pat:
            continue
        if host == pat or (pat.startswith(".") and host.endswith(pat)) or host.endswith(f".{pat}"):
            return True

    # Loopback hostname
    if host == "localhost":
        return True
    try:
        return _is_local_ip(ipaddress.ip_address(host))
    except ValueError:
        pass

    # Local DNS suffixes
    if host.endswith(".local") or host.endswith(".ts.net"):
        return True

    # Best-effort DNS resolution for bare LAN/Tailnet hostnames (e.g. Tailscale MagicDNS)
    if "." not in host:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            for info in infos:
                sockaddr = info[4]
                if not sockaddr:
                    continue
                ip = ipaddress.ip_address(sockaddr[0])
                if _is_local_ip(ip):
                    return True
        except OSError:
            return False

    return False


def _find_override(overrides: dict[str, Any], *, raw_name: str, slug: str, url: str) -> dict[str, Any]:
    if not isinstance(overrides, dict) or not overrides:
        return {}
    url_norm = url.rstrip("/").lower()
    for key, val in overrides.items():
        if not isinstance(val, dict):
            continue
        k = str(key).strip()
        k_low = k.lower().rstrip("/")
        if k == raw_name or k_low == raw_name.lower() or k_low == slug or k_low == url_norm:
            return val
    return {}


def _normalize_groups(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in raw.split(",")]
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(p).strip().lower() for p in raw]
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _lookup_provider_profile(
    providers_mod: Any,
    registered_profiles: list[Any],
    *,
    raw_name: str,
    slug: str,
    url: str,
) -> Any:
    """Find a matching registered ProviderProfile by slug, name, alias, or base_url."""
    if providers_mod is not None:
        get_profile = getattr(providers_mod, "get_provider_profile", None)
        if callable(get_profile):
            candidates: list[str] = []
            for cand in (slug, raw_name.strip(), raw_name.strip().lower(), slug.replace("-", "_")):
                if cand and cand not in candidates:
                    candidates.append(cand)
            for cand in candidates:
                try:
                    prof = get_profile(cand)
                except Exception:
                    prof = None
                if prof is not None:
                    prof_name = str(getattr(prof, "name", "") or "").strip()
                    if _slugify(prof_name) not in ("smart_router", "smart-router"):
                        return prof

    cand_keys = {k for k in (slug, _slugify(raw_name), raw_name.strip().lower()) if k}
    if cand_keys:
        for prof in registered_profiles:
            prof_name = str(getattr(prof, "name", "") or "").strip()
            if not prof_name or _slugify(prof_name) in ("smart_router", "smart-router"):
                continue
            prof_keys = {_slugify(prof_name), prof_name.lower()}
            display_name = str(getattr(prof, "display_name", "") or "").strip()
            if display_name:
                prof_keys.add(_slugify(display_name))
                prof_keys.add(display_name.lower())
            for alias in getattr(prof, "aliases", ()) or ():
                alias_str = str(alias).strip()
                if alias_str:
                    prof_keys.add(_slugify(alias_str))
                    prof_keys.add(alias_str.lower())
            if cand_keys & prof_keys:
                return prof

    url_norm = url.strip().rstrip("/").lower()
    if url_norm:
        for prof in registered_profiles:
            prof_name = str(getattr(prof, "name", "") or "").strip()
            if not prof_name or _slugify(prof_name) in ("smart_router", "smart-router"):
                continue
            prof_url = str(getattr(prof, "base_url", "") or "").strip().rstrip("/").lower()
            if prof_url and prof_url == url_norm:
                return prof

    return None


def _apply_provider_settings(
    base: dict[str, Any],
    override: dict[str, Any],
    *,
    local_hosts: list[str],
    prof: Any = None,
    global_exclude_models: Optional[list[str]] = None,
) -> Optional[dict[str, Any]]:
    merged = dict(base)
    if override:
        if override.get("enabled") is False:
            return None
        for k in ("base_url", "api_key_env", "api_key", "groups", "group", "is_local", "free_only", "tier", "default_tier", "n_ctx", "default_n_ctx"):
            if k in override and override[k] is not None:
                merged[k] = override[k]

    url = str(merged.get("base_url") or "").strip().rstrip("/")
    if not url:
        return None
    merged["base_url"] = url

    # Resolve explicit groups (supports `groups: [auto, cloud]` or single `group: cloud`)
    explicit_groups = _normalize_groups(merged.get("groups") if merged.get("groups") is not None else merged.get("group"))
    has_explicit_groups = bool(explicit_groups)

    if "is_local" in merged and merged["is_local"] is not None:
        is_local = bool(merged["is_local"])
    elif "local" in explicit_groups and "cloud" not in explicit_groups:
        is_local = True
    elif "cloud" in explicit_groups and "local" not in explicit_groups:
        is_local = False
    else:
        is_local = _is_local_url(url, local_hosts=local_hosts)

    if has_explicit_groups:
        groups = explicit_groups
    else:
        groups = ["auto", "local" if is_local else "cloud"]

    default_tier = str(
        merged.get("tier")
        or merged.get("default_tier")
        or ("local-balanced" if is_local else "cloud-balanced")
    ).strip()

    n_ctx_override = merged.get("n_ctx") if merged.get("n_ctx") is not None else merged.get("default_n_ctx")
    try:
        n_ctx_int = int(n_ctx_override) if n_ctx_override is not None else 0
    except (TypeError, ValueError):
        n_ctx_int = 0

    combined_excludes: list[str] = []
    for pat in (
        *_normalize_patterns(global_exclude_models),
        *_normalize_patterns(base.get("exclude_models")),
        *(_normalize_patterns(override.get("exclude_models")) if override else []),
    ):
        if pat not in combined_excludes:
            combined_excludes.append(pat)

    merged["is_local"] = is_local
    merged["free_only"] = bool(merged.get("free_only")) or bool(getattr(prof, "free_only", False))
    is_model_allowed = getattr(prof, "is_model_allowed", None)
    if is_model_allowed is None:
        is_model_allowed = merged.get("is_model_allowed")
    merged["is_model_allowed"] = is_model_allowed
    merged["exclude_models"] = combined_excludes
    merged["groups"] = groups
    merged["routing_group"] = ",".join(groups)
    merged["default_tier"] = default_tier
    merged["default_n_ctx"] = max(0, n_ctx_int)
    return merged


def get_configured_upstreams() -> list[dict[str, Any]]:
    """Build upstream provider list strictly from Hermes config.yaml.

    Reads `custom_providers` and merges/adds entries from `smart_router.providers`,
    then applies lightweight per-provider `smart_router.overrides` without
    requiring callers to re-specify full provider definitions.
    """
    data = _load_hermes_config()
    sr_cfg = data.get("smart_router") or {}
    local_hosts = [str(h) for h in (sr_cfg.get("local_hosts") or []) if h]
    global_exclude_models = _normalize_patterns(sr_cfg.get("exclude_models"))
    overrides = sr_cfg.get("overrides") if isinstance(sr_cfg.get("overrides"), dict) else {}

    by_url: dict[str, tuple[str, dict[str, Any]]] = {}

    for cp in data.get("custom_providers") or []:
        if not isinstance(cp, dict):
            continue
        url = str(cp.get("base_url") or cp.get("url") or "").strip().rstrip("/")
        raw_name = str(cp.get("name") or "").strip()
        if not url or not raw_name:
            continue
        slug = _slugify(raw_name)
        entry: dict[str, Any] = {
            "name": slug,
            "base_url": url,
            "api_key_env": str(cp.get("key_env") or cp.get("api_key_env") or "").strip(),
        }
        by_url[url.lower()] = (raw_name, entry)

    for sp in sr_cfg.get("providers") or []:
        if not isinstance(sp, dict):
            continue
        url = str(sp.get("base_url") or sp.get("url") or "").strip().rstrip("/")
        raw_name = str(sp.get("name") or "").strip()
        if not url:
            continue
        key = url.lower()
        existing_name, existing = by_url.get(key, (raw_name or url, {}))
        merged = dict(existing)
        merged.update(sp)
        if not merged.get("name"):
            merged["name"] = _slugify(existing_name)
        else:
            merged["name"] = _slugify(str(merged["name"]))
        if sp.get("key_env") and not sp.get("api_key_env"):
            merged["api_key_env"] = str(sp["key_env"]).strip()
        by_url[key] = (raw_name or existing_name, merged)

    try:
        import providers as _providers_mod  # type: ignore[import-not-found]
    except Exception:
        _providers_mod = None

    registered: Any = []
    if _providers_mod is not None:
        list_fn = getattr(_providers_mod, "list_providers", None)
        if callable(list_fn):
            try:
                registered = list_fn()
            except Exception:
                registered = []

    registered_profiles = list(registered.values()) if isinstance(registered, dict) else list(registered or ())
    for prof in registered_profiles:
        prof_name = str(getattr(prof, "name", "") or "").strip()
        if not prof_name or _slugify(prof_name) in ("smart_router", "smart-router"):
            continue
        if str(getattr(prof, "api_mode", "") or "").strip() != "chat_completions":
            continue
        url = str(getattr(prof, "base_url", "") or "").strip().rstrip("/")
        if not url:
            continue
        key = url.lower()
        if key in by_url:
            continue

        display_name = str(getattr(prof, "display_name", "") or prof_name).strip()
        slug = _slugify(prof_name)
        ambient = bool(getattr(prof, "ambient_credentials", False))
        env_vars = [str(v).strip() for v in (getattr(prof, "env_vars", ()) or ()) if str(v).strip()]
        active_env = next((v for v in env_vars if os.environ.get(v, "").strip()), "")
        ov_match = (
            _find_override(overrides, raw_name=prof_name, slug=slug, url=url)
            or _find_override(overrides, raw_name=display_name, slug=_slugify(display_name), url=url)
        )
        if not (ambient or active_env or ov_match):
            continue

        entry: dict[str, Any] = {
            "name": slug,
            "base_url": url,
            "api_key_env": active_env,
            "_prof": prof,
        }
        if display_name and display_name != prof_name:
            entry["_alt_name"] = display_name
        by_url[key] = (prof_name, entry)

    upstreams: list[dict[str, Any]] = []
    for key, (raw_name, entry) in by_url.items():
        alt_name = str(entry.pop("_alt_name", "") or "")
        prof = entry.pop("_prof", None)
        if prof is None:
            prof = _lookup_provider_profile(
                _providers_mod,
                registered_profiles,
                raw_name=raw_name,
                slug=entry["name"],
                url=entry["base_url"],
            )
        ov = _find_override(overrides, raw_name=raw_name, slug=entry["name"], url=entry["base_url"])
        if not ov and alt_name:
            ov = _find_override(overrides, raw_name=alt_name, slug=_slugify(alt_name), url=entry["base_url"])
        resolved = _apply_provider_settings(
            entry,
            ov,
            local_hosts=local_hosts,
            prof=prof,
            global_exclude_models=global_exclude_models,
        )
        if resolved is not None:
            upstreams.append(resolved)
    return upstreams


def get_configured_groups() -> list[str]:
    """Return top-level smart routing groups: auto, local, cloud, plus any custom groups."""
    groups = ["auto", "local", "cloud"]
    custom: set[str] = set()
    for up in get_configured_upstreams():
        for g in _normalize_groups(up.get("groups") or up.get("routing_group")):
            if g and g not in ("auto", "local", "cloud"):
                custom.add(g)
    groups.extend(sorted(custom))
    return groups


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


def _detect_n_ctx(entry: dict[str, Any], default_n_ctx: int) -> int:
    meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
    raw = (
        meta.get("n_ctx")
        or entry.get("context_length")
        or entry.get("max_model_len")
        or entry.get("input_token_limit")
        or entry.get("max_context_length")
        or entry.get("n_ctx")
        or default_n_ctx
    )
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return max(0, int(default_n_ctx or 0))


def _parse_models_payload(payload: Any, upstream: dict[str, Any]) -> list[dict[str, Any]]:
    provider = str(upstream["name"])
    base_url = str(upstream["base_url"]).rstrip("/")
    api_key_env = str(upstream.get("api_key_env") or "")
    is_local = bool(upstream["is_local"]) if upstream.get("is_local") is not None else _is_local_url(base_url)
    routing_group = str(upstream.get("routing_group") or ("auto,local" if is_local else "auto,cloud")).strip().lower()
    default_tier = str(upstream.get("default_tier") or ("local-balanced" if is_local else "cloud-balanced"))
    default_n_ctx = int(upstream.get("default_n_ctx") or 0)
    free_only = bool(upstream.get("free_only", False))
    is_model_allowed = upstream.get("is_model_allowed")
    compiled_excludes = _compile_exclude_patterns(upstream.get("exclude_models"))

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # OpenAI /v1/models format
    raw_data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(raw_data, list):
        for entry in raw_data:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "").strip()
            if not mid or mid in seen_ids:
                continue
            if not _is_chat_capable_model(entry):
                continue
            if _matches_exclude_patterns(mid, compiled_excludes):
                continue
            if not is_upstream_model_allowed(
                mid,
                base_url=base_url,
                provider=provider,
                free_only=free_only,
                is_model_allowed=is_model_allowed,
            ):
                continue
            seen_ids.add(mid)
            tier, cost_prior = classify_model_prior(
                provider=provider,
                model_id=mid,
                is_local=is_local,
                default_tier=default_tier,
                pricing=entry.get("pricing"),
            )
            raw_reasoning = entry.get("reasoning") if isinstance(entry.get("reasoning"), dict) else {}
            items.append(
                {
                    "provider": provider,
                    "model_id": mid,
                    "display_name": f"{provider}/{mid}",
                    "base_url": base_url,
                    "api_key_env": api_key_env,
                    "is_local": is_local,
                    "routing_group": routing_group,
                    "tier": tier,
                    "n_ctx": _detect_n_ctx(entry, default_n_ctx),
                    "cost_prior": cost_prior,
                    "reasoning_mandatory": raw_reasoning.get("mandatory") is True,
                }
            )

    # llama.cpp / Ollama fallback
    raw_models = payload.get("models") if isinstance(payload, dict) else None
    if isinstance(raw_models, list):
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or entry.get("model") or entry.get("name") or "").strip()
            if not mid or mid in seen_ids:
                continue
            if not _is_chat_capable_model(entry):
                continue
            if _matches_exclude_patterns(mid, compiled_excludes):
                continue
            if not is_upstream_model_allowed(
                mid,
                base_url=base_url,
                provider=provider,
                free_only=free_only,
                is_model_allowed=is_model_allowed,
            ):
                continue
            seen_ids.add(mid)
            tier, cost_prior = classify_model_prior(
                provider=provider,
                model_id=mid,
                is_local=is_local,
                default_tier=default_tier,
            )
            raw_reasoning = entry.get("reasoning") if isinstance(entry.get("reasoning"), dict) else {}
            items.append(
                {
                    "provider": provider,
                    "model_id": mid,
                    "display_name": f"{provider}/{mid}",
                    "base_url": base_url,
                    "api_key_env": api_key_env,
                    "is_local": is_local,
                    "routing_group": routing_group,
                    "tier": tier,
                    "n_ctx": _detect_n_ctx(entry, default_n_ctx),
                    "cost_prior": cost_prior,
                    "reasoning_mandatory": raw_reasoning.get("mandatory") is True,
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
            is_local = bool(up["is_local"])
            if key_env and not api_key and not is_local:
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
