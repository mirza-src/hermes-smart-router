"""SmartRouter UI & feedback hooks: /limits command, tool, and session-sticky/tool-failure tracking."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _load_router_modules():
    import types

    hermes_plugins = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes") / "plugins"
    candidates = [
        hermes_plugins / "model-providers" / "smart_router",
        hermes_plugins / "nix-managed-smart-router",
        hermes_plugins / "smart_router",
    ]
    for pkg_dir in candidates:
        if (pkg_dir / "store.py").exists():
            if "smart_router" not in sys.modules:
                pkg = types.ModuleType("smart_router")
                pkg.__path__ = [str(pkg_dir)]
                sys.modules["smart_router"] = pkg
            from smart_router.store import RouterStore  # type: ignore[import-not-found]
            from smart_router.discovery import ModelDiscovery  # type: ignore[import-not-found]

            return RouterStore, ModelDiscovery
    raise ImportError(f"Could not locate smart_router plugin under {hermes_plugins}")


def format_limits_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No discovered models recorded yet in `smart_router.db`."
    lines = [
        "| Model | Provider | Status | Rolling RPM / TPM | Header Remaining | Score |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        cd = float(r.get("cooldown_remaining_s") or 0.0)
        status = f"cooldown {int(cd)}s ({r.get('cooldown_reason') or 'err'})" if cd > 0 else "ready"
        rpm = int(r.get("rpm") or 0)
        tpm = int(r.get("tpm") or 0)
        rem_req = r.get("remaining_requests")
        rem_tok = r.get("remaining_tokens")
        if rem_req is not None or rem_tok is not None:
            hdr = f"req:{rem_req if rem_req is not None else '?'} tok:{rem_tok if rem_tok is not None else '?'}"
        else:
            hdr = "n/a"
        score = f"{float(r.get('score') or 0.8):.2f}"
        lines.append(
            f"| `{r['model_id']}` | `{r['provider']}` | {status} | {rpm} rpm / {tpm} tpm | {hdr} | {score} |"
        )
    return "\n".join(lines)


def register(ctx: Any) -> None:
    RouterStore, ModelDiscovery = _load_router_modules()
    store = RouterStore()

    def handle_limits(raw_args: str = "", **_ctx: Any) -> str:
        arg = (raw_args or "").strip().lower()
        if arg == "refresh":
            ModelDiscovery(store).refresh_if_needed(force=True)
        rows = store.get_limits_summary(window_seconds=60.0)
        return format_limits_table(rows)

    ctx.register_command(
        name="limits",
        handler=handle_limits,
        description="Show SmartRouter per-model rolling usage, cooldowns, rate-limit headers, and learned scores.",
        args_hint="[refresh]",
        argument_mode="options",
        busy_policy="dispatch",
    )

    def tool_limits(args: dict[str, Any] | None = None, **_kwargs: Any) -> str:
        refresh = bool((args or {}).get("refresh", False))
        if refresh:
            ModelDiscovery(store).refresh_if_needed(force=True)
        return format_limits_table(store.get_limits_summary(window_seconds=60.0))

    ctx.register_tool(
        name="smart_router_limits",
        toolset="smart_router",
        schema={
            "name": "smart_router_limits",
            "description": "Inspect SmartRouter per-model rolling RPM/TPM, cooldowns, rate-limit headers, and learned scores.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {
                        "type": "boolean",
                        "description": "If true, force a fresh /v1/models discovery scan across configured providers.",
                    }
                },
            },
        },
        handler=tool_limits,
        description="Read-only SmartRouter usage and rate-limit inspector.",
    )

    def inject_session_header(
        *,
        request: dict[str, Any],
        session_id: str = "",
        provider: str = "",
        **_kwargs: Any,
    ) -> dict[str, Any] | None:
        if provider not in ("smart_router", "smart-router") or not session_id:
            return None
        updated = dict(request)
        headers = dict(updated.get("extra_headers") or {})
        headers["x-hermes-session-id"] = session_id
        updated["extra_headers"] = headers
        return {"request": updated}

    ctx.register_middleware("llm_request", inject_session_header)

    def on_post_api_request(
        *,
        session_id: str = "",
        provider: str = "",
        response: dict[str, Any] | None = None,
        finish_reason: str = "",
        **_kwargs: Any,
    ) -> None:
        if provider not in ("smart_router", "smart-router") or not session_id:
            return
        sticky = store.get_sticky_model(session_id)
        if not sticky:
            return
        resp_msg = (response or {}).get("assistant_message") or {}
        content = str(resp_msg.get("content") or "")
        # Detect malformed/unparsed tool calls or empty response with tool_calls finish_reason
        malformed_tool = (
            (finish_reason == "tool_calls" and not resp_msg.get("tool_calls"))
            or "<tool_call>" in content
            or "<function=" in content
        )
        store.record_tool_failure(session_id, sticky["provider"], sticky["model_id"], failed=malformed_tool)

    ctx.register_hook("post_api_request", on_post_api_request)
