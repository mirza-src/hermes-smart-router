"""OpenAI-compatible SmartRouter client with header capture, sticky sessions, and in-place escalation."""

from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

import httpx
import openai

from .router import SmartRouter
from .store import RouterStore

logger = logging.getLogger(__name__)

INTERNAL_REASONING_KW = "_smart_router_reasoning_config"


def _is_reasoning_disabled(reasoning_config: Optional[dict[str, Any]]) -> bool:
    if not isinstance(reasoning_config, dict):
        return False
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return effort == "none" or reasoning_config.get("enabled", True) is False


def _is_openrouter_endpoint(provider: str, base_url: str) -> bool:
    prov = (provider or "").strip().lower()
    url = (base_url or "").strip().lower()
    return prov in ("openrouter", "or") or "openrouter.ai" in url


def _is_non_router_profile(prof: Any) -> bool:
    if prof is None:
        return False
    name = str(getattr(prof, "name", "") or "").strip().lower().replace(" ", "-")
    return name not in ("", "smart_router", "smart-router")


def _lookup_upstream_profile(provider: str, base_url: str) -> Any:
    """Resolve the upstream Hermes ProviderProfile by provider name, host, base_url, or custom fallback."""
    try:
        import providers as _providers_mod  # type: ignore[import-not-found]
    except Exception:
        return None

    prov_raw = (provider or "").strip().lower()
    get_profile = getattr(_providers_mod, "get_provider_profile", None)
    if callable(get_profile):
        candidates: list[str] = []
        for cand in (prov_raw, prov_raw.replace("-", "_")):
            if cand and cand not in candidates:
                candidates.append(cand)
        for cand in candidates:
            try:
                prof = get_profile(cand)
            except Exception:
                prof = None
            if _is_non_router_profile(prof):
                return prof

    profile_for_host = getattr(_providers_mod, "profile_for_host", None)
    if callable(profile_for_host) and base_url:
        try:
            prof = profile_for_host(base_url)
        except Exception:
            prof = None
        if _is_non_router_profile(prof):
            return prof

    url_norm = (base_url or "").strip().rstrip("/").lower()
    list_fn = getattr(_providers_mod, "list_providers", None)
    if callable(list_fn) and url_norm:
        try:
            registered = list_fn()
            profiles = list(registered.values()) if isinstance(registered, dict) else list(registered or ())
        except Exception:
            profiles = []
        for prof in profiles:
            if not _is_non_router_profile(prof):
                continue
            prof_url = str(getattr(prof, "base_url", "") or "").strip().rstrip("/").lower()
            if prof_url and prof_url == url_norm:
                return prof

    if callable(get_profile):
        try:
            prof = get_profile("custom")
        except Exception:
            prof = None
        if _is_non_router_profile(prof):
            return prof
    return None


def _query_reasoning_caps(provider: str, model_id: str, base_url: str) -> Optional[dict[str, Any]]:
    """Query Hermes's cached reasoning capability metadata without blocking on network."""
    prov = (provider or "").strip().lower()
    url = (base_url or "").strip().lower()
    try:
        from hermes_cli import models_reasoning_caps as _mrc  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        if _is_openrouter_endpoint(prov, url):
            caps = _mrc.openrouter_model_reasoning_capabilities(model_id)
            if caps is None:
                _mrc.warm_openrouter_reasoning_caps_async()
            return caps
        if prov in ("nous", "nous-portal", "nousresearch") or "nousresearch.com" in url:
            caps = _mrc.nous_model_reasoning_capabilities(model_id)
            if caps is None:
                _mrc.warm_nous_reasoning_caps_async()
            return caps
    except Exception:
        return None
    return None


def _apply_upstream_reasoning(
    call_kwargs: dict[str, Any],
    *,
    provider: str,
    base_url: str,
    model_id: str,
    is_local: bool,
    reasoning_config: dict[str, Any],
    reasoning_disabled: bool,
    store: RouterStore,
) -> None:
    """Translate reasoning_config via the upstream ProviderProfile (with safe fallbacks)."""
    call_kwargs.pop("reasoning_effort", None)
    is_openrouter = _is_openrouter_endpoint(provider, base_url)
    caps = _query_reasoning_caps(provider, model_id, base_url)
    if caps and caps.get("mandatory") is True:
        store.set_reasoning_mandatory(provider, model_id, True)
    supports_reasoning = bool(caps.get("supports_reasoning")) if (caps is not None and "supports_reasoning" in caps) else True

    profile_rc = {"effort": "none"} if (is_openrouter and reasoning_disabled) else dict(reasoning_config)
    profile = _lookup_upstream_profile(provider, base_url)

    eb_add: dict[str, Any] = {}
    tl_add: dict[str, Any] = {}
    if profile is not None and callable(getattr(profile, "build_api_kwargs_extras", None)):
        try:
            res = profile.build_api_kwargs_extras(
                reasoning_config=profile_rc,
                supports_reasoning=supports_reasoning,
                model=model_id,
                base_url=base_url,
            )
            if isinstance(res, tuple) and len(res) == 2:
                eb_add = dict(res[0] or {})
                tl_add = dict(res[1] or {})
        except Exception:
            logger.debug("ProviderProfile.build_api_kwargs_extras failed for %s/%s", provider, model_id, exc_info=True)
            profile = None

    if profile is None:
        effort = str(profile_rc.get("effort") or "").strip().lower()
        if is_openrouter:
            if supports_reasoning:
                if reasoning_disabled:
                    eb_add["reasoning"] = {"effort": "none"}
                elif effort:
                    eb_add["reasoning"] = {"effort": effort}
        elif reasoning_disabled:
            tl_add["reasoning_effort"] = "none"
        elif effort:
            tl_add["reasoning_effort"] = effort

    for k, v in tl_add.items():
        if k == "extra_headers" and isinstance(v, dict):
            merged_headers = dict(call_kwargs.get("extra_headers") or {})
            merged_headers.update(v)
            call_kwargs["extra_headers"] = merged_headers
        else:
            call_kwargs[k] = v

    eb = dict(call_kwargs.get("extra_body") or {})
    for k, v in eb_add.items():
        if k == "chat_template_kwargs" and isinstance(v, dict):
            ctk = dict(eb.get("chat_template_kwargs") or {})
            ctk.update(v)
            eb["chat_template_kwargs"] = ctk
        else:
            eb[k] = v

    # Some OpenRouter models (e.g. ~recursive/flint-latest:free) silently ignore {"enabled": false};
    # normalize disabled reasoning objects to {"effort": "none"}.
    if is_openrouter and reasoning_disabled:
        or_reasoning = eb.get("reasoning")
        if isinstance(or_reasoning, dict) and or_reasoning.get("enabled") is False:
            eb["reasoning"] = {"effort": "none"}

    # llama-server ignores OpenAI's reasoning_effort="none"; map disabled reasoning to
    # chat_template_kwargs.enable_thinking=False for local endpoints.
    if is_local and reasoning_disabled:
        ctk = dict(eb.get("chat_template_kwargs") or {})
        ctk.setdefault("enable_thinking", False)
        eb["chat_template_kwargs"] = ctk

    if eb:
        call_kwargs["extra_body"] = eb


def _parse_int_header(headers: Any, *names: str) -> Optional[int]:
    for name in names:
        val = headers.get(name)
        if val is not None and str(val).strip() != "":
            try:
                return int(float(str(val).strip()))
            except ValueError:
                pass
    return None


def _parse_float_header(headers: Any, *names: str) -> Optional[float]:
    for name in names:
        val = headers.get(name)
        if val is not None and str(val).strip() != "":
            try:
                return float(str(val).strip())
            except ValueError:
                pass
    return None


class _HttpEventBridge:
    """Minimal _client facade compatible with agent/served_model.py install_served_model_capture."""

    def __init__(self) -> None:
        self.event_hooks: dict[str, list[Any]] = {"response": []}

    def emit_served_model(self, served_model: str, status_code: int = 200) -> None:
        fake_resp = SimpleNamespace(
            status_code=status_code,
            headers={"x-litellm-model-name": served_model},
        )
        for hook in list(self.event_hooks.get("response", ())):
            try:
                hook(fake_resp)
            except Exception:
                logger.debug("served_model event hook error", exc_info=True)


class _CompletionsProxy:
    def __init__(self, router_client: "SmartRouterClient") -> None:
        self._rc = router_client

    def create(self, **kwargs: Any) -> Any:
        return self._rc._execute_chat_completion(**kwargs)


class _ChatProxy:
    def __init__(self, router_client: "SmartRouterClient") -> None:
        self.completions = _CompletionsProxy(router_client)


class SmartRouterClient:
    """Drop-in OpenAI-compatible client that routes across discovered local & cloud providers."""

    def __init__(
        self,
        *,
        store: RouterStore,
        router: SmartRouter,
        session_id: str = "",
        timeout: float = 120.0,
        agent_ref: Any = None,
    ) -> None:
        self.store = store
        self.router = router
        self.session_id = session_id
        self.timeout = timeout
        self._agent_ref = agent_ref
        self.api_key = "smart-router"
        self.base_url = "smart-router://local"
        self.default_headers: dict[str, str] = {}
        self.max_retries = 0
        self._client = _HttpEventBridge()
        self.chat = _ChatProxy(self)
        self._upstream_clients: dict[tuple[str, str, str], openai.OpenAI] = {}
        self._client_lock = threading.Lock()
        self._active_route_tls = threading.local()

    def _get_upstream_client(self, provider: str, base_url: str, api_key: str) -> openai.OpenAI:
        cache_key = (provider, base_url, api_key or "local")
        with self._client_lock:
            existing = self._upstream_clients.get(cache_key)
            if existing is not None:
                return existing

            def _on_http_response(response: httpx.Response) -> None:
                ctx = getattr(self._active_route_tls, "current", None)
                if not ctx:
                    return
                prov, mid = ctx
                headers = response.headers
                rem_req = _parse_int_header(headers, "x-ratelimit-remaining-requests", "ratelimit-remaining-requests")
                rem_tok = _parse_int_header(headers, "x-ratelimit-remaining-tokens", "ratelimit-remaining-tokens")
                lim_req = _parse_int_header(headers, "x-ratelimit-limit-requests", "ratelimit-limit-requests")
                lim_tok = _parse_int_header(headers, "x-ratelimit-limit-tokens", "ratelimit-limit-tokens")
                reset_req = str(headers.get("x-ratelimit-reset-requests") or "")
                reset_tok = str(headers.get("x-ratelimit-reset-tokens") or "")
                retry_after = _parse_float_header(headers, "retry-after")
                if any(v is not None for v in (rem_req, rem_tok, lim_req, lim_tok, retry_after)) or reset_req or reset_tok:
                    self.store.update_rate_limit(
                        prov,
                        mid,
                        remaining_requests=rem_req,
                        remaining_tokens=rem_tok,
                        limit_requests=lim_req,
                        limit_tokens=lim_tok,
                        reset_requests=reset_req,
                        reset_tokens=reset_tok,
                        retry_after_s=retry_after,
                    )
                if 200 <= response.status_code < 300:
                    hdr_model = (
                        str(headers.get("x-served-model") or "").strip()
                        or str(headers.get("x-litellm-model-name") or "").strip()
                    )
                    node_name = str(headers.get("x-local-ai-node") or "").strip()
                    if node_name:
                        served = hdr_model if hdr_model.startswith(f"{node_name}/") else f"{node_name}/{mid}"
                    elif "/" in hdr_model:
                        served = hdr_model
                    else:
                        served = f"{prov}/{mid}"
                    self._client.emit_served_model(served, status_code=response.status_code)
                    if self._agent_ref is not None:
                        ag = self._agent_ref()
                        if ag is not None:
                            ag.last_served_model = served

            http_client = httpx.Client(
                timeout=self.timeout,
                event_hooks={"response": [_on_http_response]},
            )
            client = openai.OpenAI(
                base_url=base_url,
                api_key=api_key or "local",
                http_client=http_client,
                max_retries=0,  # SmartRouter handles retries/escalation across providers
            )
            self._upstream_clients[cache_key] = client
            return client

    def _wrap_stream(
        self,
        stream: Any,
        *,
        provider: str,
        model_id: str,
        task_type: str,
        session_id: str,
        start_ts: float,
    ) -> Any:
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0
        try:
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    total_tok = int(getattr(usage, "total_tokens", 0) or 0)
                yield chunk
        finally:
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            self.store.record_outcome(
                session_id=session_id,
                provider=provider,
                model_id=model_id,
                task_type=task_type,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                total_tokens=total_tok,
                latency_ms=latency_ms,
                status_code=200,
                success=True,
            )

    def _execute_chat_completion(self, **kwargs: Any) -> Any:
        requested_model = str(kwargs.get("model") or "auto")
        messages = kwargs.get("messages") or []
        tools = kwargs.get("tools")
        extra_headers = dict(kwargs.get("extra_headers") or {})
        session_id = str(extra_headers.pop("x-hermes-session-id", "") or self.session_id or "")

        raw_rc = kwargs.get(INTERNAL_REASONING_KW)
        if isinstance(raw_rc, dict):
            reasoning_config: Optional[dict[str, Any]] = dict(raw_rc)
        elif kwargs.get("reasoning_effort"):
            eff = str(kwargs.get("reasoning_effort") or "").strip().lower()
            reasoning_config = {"effort": eff} if eff else None
        else:
            reasoning_config = None
        reasoning_disabled = _is_reasoning_disabled(reasoning_config)

        exclude: set[tuple[str, str]] = set()
        last_exc: Optional[Exception] = None

        for attempt in range(4):
            candidates, task_type = self.router.select_candidates(
                requested_model=requested_model,
                messages=messages,
                tools=tools,
                session_id=session_id,
                exclude=exclude,
                reasoning_disabled=reasoning_disabled,
            )
            if not candidates:
                break

            cand = candidates[0]
            provider = cand["provider"]
            model_id = cand["model_id"]
            exclude.add((provider, model_id))

            key_env = str(cand.get("api_key_env") or "").strip()
            api_key = os.environ.get(key_env, "").strip() if key_env else "local"
            upstream = self._get_upstream_client(provider, cand["base_url"], api_key)

            call_kwargs = dict(kwargs)
            call_kwargs.pop(INTERNAL_REASONING_KW, None)
            call_kwargs["model"] = model_id
            if extra_headers:
                call_kwargs["extra_headers"] = extra_headers
            else:
                call_kwargs.pop("extra_headers", None)
            if reasoning_config is not None:
                _apply_upstream_reasoning(
                    call_kwargs,
                    provider=provider,
                    base_url=str(cand.get("base_url") or ""),
                    model_id=model_id,
                    is_local=bool(cand.get("is_local")),
                    reasoning_config=reasoning_config,
                    reasoning_disabled=reasoning_disabled,
                    store=self.store,
                )

            # Ensure streaming returns usage when supported
            if call_kwargs.get("stream"):
                stream_opts = dict(call_kwargs.get("stream_options") or {})
                stream_opts.setdefault("include_usage", True)
                call_kwargs["stream_options"] = stream_opts

            start_ts = time.perf_counter()
            self._active_route_tls.current = (provider, model_id)
            try:
                resp = upstream.chat.completions.create(**call_kwargs)
                # Update sticky session immediately on successful dispatch (skip explicit overrides)
                if session_id and task_type != "EXPLICIT":
                    self.store.set_sticky_model(
                        session_id,
                        task_type,
                        provider,
                        model_id,
                        requested_model=requested_model,
                        consecutive_tool_failures=0,
                        reasoning_disabled=reasoning_disabled,
                    )

                if call_kwargs.get("stream"):
                    return self._wrap_stream(
                        resp,
                        provider=provider,
                        model_id=model_id,
                        task_type=task_type,
                        session_id=session_id,
                        start_ts=start_ts,
                    )

                latency_ms = (time.perf_counter() - start_ts) * 1000.0
                usage = getattr(resp, "usage", None)
                self.store.record_outcome(
                    session_id=session_id,
                    provider=provider,
                    model_id=model_id,
                    task_type=task_type,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                    latency_ms=latency_ms,
                    status_code=200,
                    success=True,
                )
                return resp

            except openai.RateLimitError as exc:
                last_exc = exc
                latency_ms = (time.perf_counter() - start_ts) * 1000.0
                retry_after = 60.0
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None:
                    ra = _parse_float_header(resp_obj.headers, "retry-after")
                    if ra is not None:
                        retry_after = max(5.0, ra)
                self.store.set_cooldown(provider, model_id, retry_after, reason="429_rate_limit")
                self.store.record_outcome(
                    session_id=session_id,
                    provider=provider,
                    model_id=model_id,
                    task_type=task_type,
                    latency_ms=latency_ms,
                    status_code=429,
                    success=False,
                )
                logger.warning("SmartRouter %s/%s hit 429 (cooldown %.0fs); escalating...", provider, model_id, retry_after)

            except (openai.APIStatusError, openai.APIConnectionError, openai.APITimeoutError) as exc:
                last_exc = exc
                latency_ms = (time.perf_counter() - start_ts) * 1000.0
                status = int(getattr(exc, "status_code", 0) or 0)
                if status == 400 and reasoning_disabled:
                    err_l = str(exc).lower()
                    if "reasoning" in err_l and ("mandatory" in err_l or "cannot be disabled" in err_l):
                        self.store.set_reasoning_mandatory(provider, model_id, True)
                        logger.warning(
                            "SmartRouter %s/%s requires reasoning (cannot disable); marking mandatory and escalating...",
                            provider,
                            model_id,
                        )
                        continue
                if 400 <= status < 500 and status not in (408, 429):
                    # Non-retryable client error (e.g. 400 bad request)
                    self.store.record_outcome(
                        session_id=session_id,
                        provider=provider,
                        model_id=model_id,
                        task_type=task_type,
                        latency_ms=latency_ms,
                        status_code=status,
                        success=False,
                    )
                    raise
                cooldown = 30.0 if status >= 500 else 20.0
                self.store.set_cooldown(provider, model_id, cooldown, reason=f"http_{status or 'conn'}")
                self.store.record_outcome(
                    session_id=session_id,
                    provider=provider,
                    model_id=model_id,
                    task_type=task_type,
                    latency_ms=latency_ms,
                    status_code=status,
                    success=False,
                )
                logger.warning("SmartRouter %s/%s failed (%s); escalating...", provider, model_id, status or type(exc).__name__)
            finally:
                self._active_route_tls.current = None

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"SmartRouter: no eligible models available for '{requested_model}'")
