"""Self-improving, privacy-aware, session-sticky model router."""

from __future__ import annotations

import logging
import os
import random
import re
import time
from typing import Any, Optional

import httpx

from .discovery import ModelDiscovery, get_configured_upstreams, is_free_model, is_upstream_model_allowed
from .store import RouterStore

logger = logging.getLogger(__name__)

# Secrets / private infra regex (mirrors TailnetAutoRouter)
SECRET_RE = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|\b[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|TOKEN)\s*=\s*\S+)",
    re.IGNORECASE,
)

_DEEP_KEYWORDS_RE = re.compile(
    r"\b(architect|architecture|refactor|debug|root cause|security audit|prove|theorem|migration|benchmark|compare)\b",
    re.IGNORECASE,
)

TIER_RANK = {
    "local-fast": 1,
    "cloud-fast": 2,
    "local-balanced": 3,
    "cloud-balanced": 4,
    "local-deep": 5,
    "cloud-deep": 6,
}

VIRTUAL_MODELS = ("auto", "auto-private", "local", "local-fast", "local-balanced", "local-deep", "cloud")


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
            return "\n".join(parts)
    return ""


def _estimate_tokens(messages: list[dict[str, Any]], tools: Any = None) -> int:
    total_chars = 0
    for msg in messages or []:
        c = msg.get("content")
        if isinstance(c, str):
            total_chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    total_chars += len(str(part.get("text", "")))
    if tools:
        total_chars += len(str(tools)) // 2
    return max(64, total_chars // 4)


def _classify_with_local_fast(user_text: str, candidates: list[dict[str, Any]]) -> Optional[tuple[str, str]]:
    """Use local-fast with a 2s timeout to classify <EASY|BALANCED|DEEP> <PUBLIC|PRIVATE>."""
    fast = next((m for m in candidates if m["tier"] == "local-fast" and float(m.get("cooldown_until") or 0.0) <= time.time()), None)
    if not fast or not user_text.strip():
        return None
    snippet = user_text.strip()[:800]
    prompt = (
        "Classify the user prompt into two words: <EASY|BALANCED|DEEP> <PUBLIC|PRIVATE>.\n"
        "EASY=simple Q&A/chat; BALANCED=coding/tools/multi-step; DEEP=complex architecture/reasoning.\n"
        "PRIVATE=personal/credentials/local infra; PUBLIC=general knowledge.\n"
        f"Prompt: {snippet}\nAnswer:"
    )
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.post(
                f"{fast['base_url'].rstrip('/')}/chat/completions",
                json={
                    "model": fast["model_id"],
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
        if resp.status_code != 200:
            return None
        text = str(resp.json()["choices"][0]["message"]["content"]).upper()
        complexity = "DEEP" if "DEEP" in text else ("EASY" if "EASY" in text else "BALANCED")
        privacy = "PRIVATE" if "PRIVATE" in text else "PUBLIC"
        return (complexity, privacy)
    except Exception:
        return None


def classify_task(
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    candidates: list[dict[str, Any]],
    requested_model: str,
) -> tuple[str, bool]:
    """Return (complexity: EASY|BALANCED|DEEP, is_private: bool)."""
    user_text = _extract_last_user_text(messages)
    secret_hit = bool(SECRET_RE.search(user_text))
    is_private = (
        False
        if requested_model == "cloud"
        else (secret_hit or requested_model in ("auto-private", "local", "local-fast", "local-balanced", "local-deep"))
    )

    # Fast deterministic check for short/simple prompts vs tool-heavy/deep prompts
    if requested_model == "local-fast":
        return ("EASY", True)
    if requested_model == "local-deep":
        return ("DEEP", True)

    # Try local-fast classifier only on non-trivial turns without obvious tool-loop continuation
    if requested_model != "cloud" and len(messages or []) <= 4 and len(user_text) > 20:
        res = _classify_with_local_fast(user_text, candidates)
        if res is not None:
            comp, priv = res
            return (comp, is_private or (priv == "PRIVATE"))

    # Heuristic fallback
    if _DEEP_KEYWORDS_RE.search(user_text) or len(user_text) > 3000:
        return ("DEEP", is_private)
    if tools or len(messages or []) > 4 or len(user_text) > 400:
        return ("BALANCED", is_private)
    return ("EASY", is_private)


def _model_groups(m: dict[str, Any]) -> set[str]:
    raw = m.get("groups")
    if isinstance(raw, (list, tuple, set)):
        groups = {str(g).strip().lower() for g in raw if str(g).strip()}
        if groups:
            return groups
    rg = str(m.get("routing_group") or "").strip().lower()
    if rg:
        groups = {g.strip() for g in rg.split(",") if g.strip()}
        if groups:
            return groups
    return {"auto", "local" if m.get("is_local") else "cloud"}


class SmartRouter:
    """Selects and ranks eligible upstream models with sticky caching and auto-escalation."""

    def __init__(self, store: RouterStore, discovery: ModelDiscovery) -> None:
        self.store = store
        self.discovery = discovery

    def _is_model_allowed(
        self,
        m: dict[str, Any],
        *,
        upstream_policies: Optional[dict[str, dict[str, Any]]] = None,
        free_only_providers: Optional[set[str]] = None,
    ) -> bool:
        prov = str(m.get("provider") or "").strip().lower()
        mid = str(m.get("model_id") or "")
        base_url = str(m.get("base_url") or "")
        up = (upstream_policies or {}).get(prov)
        if up is not None:
            return is_upstream_model_allowed(
                mid,
                base_url=base_url,
                provider=prov,
                free_only=bool(up.get("free_only", False)),
                is_model_allowed=up.get("is_model_allowed"),
            )
        if free_only_providers and prov in free_only_providers:
            return is_free_model(mid, base_url=base_url, provider=prov)
        return True

    def _is_eligible(
        self,
        m: dict[str, Any],
        *,
        est_tokens: int,
        now: float,
        require_local: bool,
        require_cloud: bool,
        required_group: Optional[str] = None,
        free_only_providers: Optional[set[str]] = None,
        upstream_policies: Optional[dict[str, dict[str, Any]]] = None,
        relax_limits: bool = False,
    ) -> bool:
        if float(m.get("cooldown_until") or 0.0) > now:
            return False
        if not self._is_model_allowed(
            m,
            upstream_policies=upstream_policies,
            free_only_providers=free_only_providers,
        ):
            return False
        m_groups = _model_groups(m)
        if required_group and required_group not in m_groups:
            return False
        if require_local and not (m.get("is_local") or "local" in m_groups):
            return False
        if require_cloud and (m.get("is_local") and "cloud" not in m_groups):
            return False
        # Cloud provider must have API key in env if api_key_env is set
        key_env = str(m.get("api_key_env") or "").strip()
        if key_env and not m.get("is_local") and not os.environ.get(key_env, "").strip():
            return False
        if relax_limits:
            if int(m.get("n_ctx") or 32768) < est_tokens:
                return False
            return True
        # Pre-flight rate-limit header safety check
        rem_req = m.get("remaining_requests")
        if rem_req is not None and int(rem_req) <= 1:
            return False
        rem_tok = m.get("remaining_tokens")
        if rem_tok is not None and int(rem_tok) < est_tokens:
            return False
        # Context window check with 15% output reserve (clamped [1024, 8192])
        reserve = max(1024, min(8192, int(est_tokens * 0.15)))
        if int(m.get("n_ctx") or 32768) < (est_tokens + reserve):
            return False
        return True

    def select_candidates(
        self,
        *,
        requested_model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        session_id: str = "",
        exclude: Optional[set[tuple[str, str]]] = None,
        reasoning_disabled: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """Return ordered list of candidate models and detected task_type."""
        pool = self.discovery.refresh_if_needed()
        upstream_policies = {
            str(up["name"]).strip().lower(): up
            for up in get_configured_upstreams()
            if up.get("name")
        }
        now = time.time()
        est_tokens = _estimate_tokens(messages, tools)
        exclude = exclude or set()

        req = (requested_model or "auto").strip()
        # Strip smart_router/ prefix if present
        if req.startswith("smart_router/"):
            req = req[len("smart_router/"):]

        # 1. Check custom routing groups (anything other than built-in virtual models)
        pool_groups: set[str] = set()
        for m in pool:
            for g in _model_groups(m):
                if g not in ("auto", "local", "cloud"):
                    pool_groups.add(g)
        required_group: Optional[str] = req.lower() if req.lower() in pool_groups else ("auto" if req.lower() == "auto" else None)

        # 2. Explicit concrete model selection: <provider>/<model_id> or exact <model_id>
        if req not in VIRTUAL_MODELS and req.lower() not in pool_groups:
            exact = []
            for m in pool:
                full = f"{m['provider']}/{m['model_id']}"
                if (req == full or req == m["model_id"]) and (m["provider"], m["model_id"]) not in exclude:
                    if not self._is_model_allowed(m, upstream_policies=upstream_policies):
                        continue
                    if float(m.get("cooldown_until") or 0.0) <= now:
                        exact.append(m)
            return (exact, "EXPLICIT")

        # 3. Virtual model / group routing
        task_type, is_private = classify_task(messages, tools=tools, candidates=pool, requested_model=req)
        if required_group and required_group != "auto":
            require_local = False
            require_cloud = False
        else:
            require_local = req in ("local", "local-fast", "local-balanced", "local-deep") or (is_private and req != "cloud")
            require_cloud = req == "cloud"

        eligible = [
            m
            for m in pool
            if (m["provider"], m["model_id"]) not in exclude
            and self._is_eligible(
                m,
                est_tokens=est_tokens,
                now=now,
                require_local=require_local,
                require_cloud=require_cloud,
                required_group=required_group,
                upstream_policies=upstream_policies,
            )
        ]

        # If strict limits yielded nothing, relax only rate-limit preflight and 15% context reserve
        if not eligible:
            eligible = [
                m
                for m in pool
                if (m["provider"], m["model_id"]) not in exclude
                and self._is_eligible(
                    m,
                    est_tokens=est_tokens,
                    now=now,
                    require_local=require_local,
                    require_cloud=require_cloud,
                    required_group=required_group,
                    upstream_policies=upstream_policies,
                    relax_limits=True,
                )
            ]

        if not eligible:
            return ([], task_type)

        # Deprioritize models known to require reasoning when reasoning is disabled;
        # keep them only as a last-resort fallback if no non-mandatory candidates exist.
        if reasoning_disabled:
            non_mandatory = [m for m in eligible if not bool(m.get("reasoning_mandatory"))]
            if non_mandatory:
                eligible = non_mandatory

        # Target tier preference
        if req in ("local-fast", "local-balanced", "local-deep"):
            target_tier = req
        elif task_type == "EASY":
            if require_cloud:
                target_tier = "cloud-fast"
            elif require_local:
                target_tier = "local-fast"
            else:
                target_tier = "cloud-fast" if est_tokens > 4096 else "local-fast"
        elif task_type == "BALANCED":
            target_tier = "local-balanced" if require_local else "cloud-balanced"
        else:
            target_tier = "local-deep" if require_local else "cloud-deep"

        target_rank = TIER_RANK.get(target_tier, 3)

        # Check session-sticky model first (scoped by requested model and thinking mode)
        sticky = self.store.get_sticky_model(session_id, req.lower()) if session_id else None
        sticky_key: Optional[tuple[str, str]] = None
        if (
            sticky
            and int(sticky.get("consecutive_tool_failures") or 0) < 2
            and bool(sticky.get("reasoning_disabled", 0)) == bool(reasoning_disabled)
        ):
            s_key = (sticky["provider"], sticky["model_id"])
            if any((m["provider"], m["model_id"]) == s_key for m in eligible):
                sticky_key = s_key

        def _rank_key(m: dict[str, Any]) -> tuple[Any, ...]:
            key = (m["provider"], m["model_id"])
            if sticky_key and key == sticky_key:
                return (0, 0, 0.0)
            m_rank = TIER_RANK.get(m["tier"], 4)
            # Prefer target tier or one step up over downgrading, then cheapest cost_prior, then highest learned score
            tier_dist = abs(m_rank - target_rank) + (0.5 if m_rank < target_rank else 0.0)
            score = float(m.get("score") or 0.8)
            score_penalty = 0.0 if score >= 0.65 else (0.65 - score) * 10.0
            return (1, tier_dist + score_penalty, float(m.get("cost_prior") or 1.0), -score)

        eligible.sort(key=_rank_key)

        # 5% exploration for newly discovered models with < 3 calls when no sticky model is active
        if not sticky_key and len(eligible) > 1 and random.random() < 0.05:
            untested = [m for m in eligible if int(m.get("total_calls") or 0) < 3]
            if untested:
                pick = random.choice(untested)
                eligible.remove(pick)
                eligible.insert(0, pick)

        return (eligible, task_type)
