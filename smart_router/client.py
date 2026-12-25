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

        exclude: set[tuple[str, str]] = set()
        last_exc: Optional[Exception] = None

        for attempt in range(4):
            candidates, task_type = self.router.select_candidates(
                requested_model=requested_model,
                messages=messages,
                tools=tools,
                session_id=session_id,
                exclude=exclude,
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
            call_kwargs["model"] = model_id
            # llama-server ignores OpenAI's reasoning_effort="none"; map it to
            # chat_template_kwargs.enable_thinking=False for local endpoints.
            if cand.get("is_local") and call_kwargs.get("reasoning_effort") == "none":
                eb = dict(call_kwargs.get("extra_body") or {})
                ctk = dict(eb.get("chat_template_kwargs") or {})
                ctk.setdefault("enable_thinking", False)
                eb["chat_template_kwargs"] = ctk
                call_kwargs["extra_body"] = eb
            # OpenRouter expects extra_body.reasoning instead of top-level reasoning_effort.
            if "openrouter.ai" in str(cand.get("base_url") or "").lower() and "reasoning_effort" in call_kwargs:
                effort_val = str(call_kwargs.pop("reasoning_effort") or "").strip().lower()
                eb = dict(call_kwargs.get("extra_body") or {})
                if effort_val == "none":
                    eb["reasoning"] = {"enabled": False}
                elif effort_val:
                    eb["reasoning"] = {"effort": effort_val}
                call_kwargs["extra_body"] = eb
            if extra_headers:
                call_kwargs["extra_headers"] = extra_headers
            else:
                call_kwargs.pop("extra_headers", None)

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
                if status == 400 and kwargs.get("reasoning_effort") == "none":
                    err_l = str(exc).lower()
                    if "reasoning" in err_l and ("mandatory" in err_l or "cannot be disabled" in err_l):
                        logger.warning("SmartRouter %s/%s requires reasoning (cannot disable); escalating...", provider, model_id)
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
