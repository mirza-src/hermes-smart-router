"""Thread-safe SQLite state store for SmartRouter (models, usage, rate limits, sticky sessions)."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


def _sticky_scope_key(session_id: str, requested_model: str = "") -> str:
    """Build a session_sticky key scoped by (session_id, normalized requested_model)."""
    sid = (session_id or "").strip()
    if not sid:
        return ""
    req = (requested_model or "").strip()
    if req.startswith("smart_router/"):
        req = req[len("smart_router/"):]
    req_norm = req.strip().lower()
    return f"{sid}::{req_norm}" if req_norm else sid


def default_db_path() -> Path:
    hermes_home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return hermes_home / "smart_router.db"


class RouterStore:
    """Persistent SQLite store for discovered models, usage metrics, rate limits, and sticky state."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS models (
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                base_url TEXT NOT NULL,
                api_key_env TEXT NOT NULL DEFAULT '',
                is_local INTEGER NOT NULL DEFAULT 0,
                routing_group TEXT NOT NULL DEFAULT '',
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
                reasoning_mandatory INTEGER NOT NULL DEFAULT 0,
                last_seen_at REAL NOT NULL DEFAULT 0.0,
                discovered_at REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (provider, model_id)
            );

            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                task_type TEXT NOT NULL DEFAULT 'BALANCED',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                status_code INTEGER NOT NULL DEFAULT 200,
                tool_failures INTEGER NOT NULL DEFAULT 0,
                success INTEGER NOT NULL DEFAULT 1
            );

            CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(ts);
            CREATE INDEX IF NOT EXISTS idx_usage_model_ts ON usage_events(provider, model_id, ts);

            CREATE TABLE IF NOT EXISTS rate_limits (
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                remaining_requests INTEGER,
                remaining_tokens INTEGER,
                limit_requests INTEGER,
                limit_tokens INTEGER,
                reset_requests TEXT NOT NULL DEFAULT '',
                reset_tokens TEXT NOT NULL DEFAULT '',
                retry_after_s REAL,
                updated_at REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (provider, model_id)
            );

            CREATE TABLE IF NOT EXISTS session_sticky (
                session_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL DEFAULT 'BALANCED',
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                consecutive_tool_failures INTEGER NOT NULL DEFAULT 0,
                reasoning_disabled INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL DEFAULT 0.0
            );
            """
        )
        # Lightweight migrations for existing DBs
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(models)").fetchall()}
        if "routing_group" not in cols:
            self._conn.execute("ALTER TABLE models ADD COLUMN routing_group TEXT NOT NULL DEFAULT ''")
        if "reasoning_mandatory" not in cols:
            self._conn.execute("ALTER TABLE models ADD COLUMN reasoning_mandatory INTEGER NOT NULL DEFAULT 0")
        sticky_cols = {row[1] for row in self._conn.execute("PRAGMA table_info(session_sticky)").fetchall()}
        if "reasoning_disabled" not in sticky_cols:
            self._conn.execute("ALTER TABLE session_sticky ADD COLUMN reasoning_disabled INTEGER NOT NULL DEFAULT 0")
        self._conn.commit()

    def upsert_discovered_models(self, models: list[dict[str, Any]]) -> None:
        """Insert newly discovered models, refresh metadata, and expire replaced IDs per provider."""
        now = time.time()
        by_provider: dict[str, list[str]] = {}
        with self._lock:
            for m in models:
                by_provider.setdefault(m["provider"], []).append(m["model_id"])
                self._conn.execute(
                    """
                    INSERT INTO models (
                        provider, model_id, display_name, base_url, api_key_env,
                        is_local, routing_group, tier, n_ctx, cost_prior,
                        reasoning_mandatory, last_seen_at, discovered_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(provider, model_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        base_url = excluded.base_url,
                        api_key_env = excluded.api_key_env,
                        is_local = excluded.is_local,
                        routing_group = excluded.routing_group,
                        tier = excluded.tier,
                        n_ctx = CASE WHEN excluded.n_ctx > 0 THEN excluded.n_ctx ELSE models.n_ctx END,
                        cost_prior = excluded.cost_prior,
                        reasoning_mandatory = MAX(models.reasoning_mandatory, excluded.reasoning_mandatory),
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        m["provider"],
                        m["model_id"],
                        m.get("display_name") or f"{m['provider']}/{m['model_id']}",
                        m["base_url"],
                        m.get("api_key_env", ""),
                        1 if m.get("is_local") else 0,
                        ",".join(str(g).strip().lower() for g in m["groups"] if str(g).strip())
                        if isinstance(m.get("groups"), (list, tuple, set)) and m.get("groups")
                        else str(m.get("routing_group") or ("auto,local" if m.get("is_local") else "auto,cloud")).strip().lower(),
                        m.get("tier", "cloud-balanced"),
                        int(m.get("n_ctx") or 0),
                        float(m.get("cost_prior", 1.0)),
                        1 if m.get("reasoning_mandatory") else 0,
                        now,
                        now,
                    ),
                )
            for prov, active_ids in by_provider.items():
                placeholders = ",".join("?" for _ in active_ids)
                self._conn.execute(
                    f"UPDATE models SET last_seen_at = 0 WHERE provider = ? AND model_id NOT IN ({placeholders})",
                    (prov, *active_ids),
                )
            self._conn.commit()

    def list_models(self, *, max_stale_seconds: float = 3600.0) -> list[dict[str, Any]]:
        cutoff = time.time() - max_stale_seconds
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.*, r.remaining_requests, r.remaining_tokens, r.limit_requests, r.limit_tokens,
                       r.reset_requests, r.reset_tokens, r.retry_after_s, r.updated_at AS rl_updated_at
                FROM models m
                LEFT JOIN rate_limits r ON m.provider = r.provider AND m.model_id = r.model_id
                WHERE m.last_seen_at >= ?
                ORDER BY m.is_local DESC, m.cost_prior ASC, m.score DESC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(row) for row in rows]

    def update_rate_limit(
        self,
        provider: str,
        model_id: str,
        *,
        remaining_requests: Optional[int] = None,
        remaining_tokens: Optional[int] = None,
        limit_requests: Optional[int] = None,
        limit_tokens: Optional[int] = None,
        reset_requests: str = "",
        reset_tokens: str = "",
        retry_after_s: Optional[float] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rate_limits (
                    provider, model_id, remaining_requests, remaining_tokens,
                    limit_requests, limit_tokens, reset_requests, reset_tokens,
                    retry_after_s, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, model_id) DO UPDATE SET
                    remaining_requests = COALESCE(excluded.remaining_requests, rate_limits.remaining_requests),
                    remaining_tokens = COALESCE(excluded.remaining_tokens, rate_limits.remaining_tokens),
                    limit_requests = COALESCE(excluded.limit_requests, rate_limits.limit_requests),
                    limit_tokens = COALESCE(excluded.limit_tokens, rate_limits.limit_tokens),
                    reset_requests = CASE WHEN excluded.reset_requests != '' THEN excluded.reset_requests ELSE rate_limits.reset_requests END,
                    reset_tokens = CASE WHEN excluded.reset_tokens != '' THEN excluded.reset_tokens ELSE rate_limits.reset_tokens END,
                    retry_after_s = COALESCE(excluded.retry_after_s, rate_limits.retry_after_s),
                    updated_at = excluded.updated_at
                """,
                (
                    provider,
                    model_id,
                    remaining_requests,
                    remaining_tokens,
                    limit_requests,
                    limit_tokens,
                    reset_requests,
                    reset_tokens,
                    retry_after_s,
                    now,
                ),
            )
            self._conn.commit()

    def set_cooldown(self, provider: str, model_id: str, cooldown_seconds: float, reason: str = "rate_limit") -> None:
        until = time.time() + max(1.0, float(cooldown_seconds))
        with self._lock:
            self._conn.execute(
                """
                UPDATE models
                SET cooldown_until = MAX(cooldown_until, ?),
                    cooldown_reason = ?
                WHERE provider = ? AND model_id = ?
                """,
                (until, reason, provider, model_id),
            )
            self._conn.commit()

    def set_reasoning_mandatory(self, provider: str, model_id: str, mandatory: bool = True) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE models SET reasoning_mandatory = ? WHERE provider = ? AND model_id = ?",
                (1 if mandatory else 0, provider, model_id),
            )
            self._conn.commit()

    def record_outcome(
        self,
        *,
        session_id: str,
        provider: str,
        model_id: str,
        task_type: str = "BALANCED",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: float = 0.0,
        status_code: int = 200,
        tool_failures: int = 0,
        success: bool = True,
    ) -> None:
        now = time.time()
        if total_tokens <= 0 and (prompt_tokens > 0 or completion_tokens > 0):
            total_tokens = prompt_tokens + completion_tokens
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_events (
                    ts, session_id, provider, model_id, task_type,
                    prompt_tokens, completion_tokens, total_tokens,
                    latency_ms, status_code, tool_failures, success
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    session_id or "",
                    provider,
                    model_id,
                    task_type,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    float(latency_ms),
                    int(status_code),
                    int(tool_failures),
                    1 if success else 0,
                ),
            )
            # Exponential moving average score update: +reward on clean success, penalty on errors/tool failures
            target_obs = 1.0 if (success and tool_failures == 0) else (0.2 if status_code == 200 else 0.0)
            alpha = 0.15
            err_429 = 1 if status_code == 429 else 0
            err_5xx = 1 if status_code >= 500 or status_code == 0 else 0
            self._conn.execute(
                """
                UPDATE models
                SET total_calls = total_calls + 1,
                    success_calls = success_calls + ?,
                    tool_failures = tool_failures + ?,
                    errors_429 = errors_429 + ?,
                    errors_5xx = errors_5xx + ?,
                    score = MAX(0.05, MIN(1.0, score * (1.0 - ?) + ? * ?))
                WHERE provider = ? AND model_id = ?
                """,
                (
                    1 if success else 0,
                    int(tool_failures),
                    err_429,
                    err_5xx,
                    alpha,
                    alpha,
                    target_obs,
                    provider,
                    model_id,
                ),
            )
            self._conn.commit()

    def get_sticky_model(
        self,
        session_id: str,
        requested_model: str = "",
        *,
        ttl_seconds: float = 3600.0,
    ) -> Optional[dict[str, Any]]:
        sid = (session_id or "").strip()
        if not sid:
            return None
        cutoff = time.time() - ttl_seconds
        with self._lock:
            if requested_model:
                scope_key = _sticky_scope_key(sid, requested_model)
                row = self._conn.execute(
                    "SELECT * FROM session_sticky WHERE session_id = ? AND updated_at >= ?",
                    (scope_key, cutoff),
                ).fetchone()
                if row is not None:
                    return dict(row)
                # Backward compatibility for unscoped sticky writes when querying 'auto'
                if scope_key == f"{sid}::auto":
                    row = self._conn.execute(
                        "SELECT * FROM session_sticky WHERE session_id = ? AND updated_at >= ?",
                        (sid, cutoff),
                    ).fetchone()
                    return dict(row) if row else None
                return None

            prefix = f"{sid}::"
            row = self._conn.execute(
                """
                SELECT * FROM session_sticky
                WHERE (session_id = ? OR substr(session_id, 1, ?) = ?) AND updated_at >= ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (sid, len(prefix), prefix, cutoff),
            ).fetchone()
            return dict(row) if row else None

    def set_sticky_model(
        self,
        session_id: str,
        task_type: str,
        provider: str,
        model_id: str,
        *,
        requested_model: str = "",
        consecutive_tool_failures: int = 0,
        reasoning_disabled: bool = False,
    ) -> None:
        scope_key = _sticky_scope_key(session_id, requested_model)
        if not scope_key:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO session_sticky (
                    session_id, task_type, provider, model_id,
                    consecutive_tool_failures, reasoning_disabled, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    task_type = excluded.task_type,
                    provider = excluded.provider,
                    model_id = excluded.model_id,
                    consecutive_tool_failures = excluded.consecutive_tool_failures,
                    reasoning_disabled = excluded.reasoning_disabled,
                    updated_at = excluded.updated_at
                """,
                (
                    scope_key,
                    task_type,
                    provider,
                    model_id,
                    int(consecutive_tool_failures),
                    1 if reasoning_disabled else 0,
                    now,
                ),
            )
            self._conn.commit()

    def record_tool_failure(
        self,
        session_id: str,
        provider: str,
        model_id: str,
        *,
        failed: bool,
        requested_model: str = "",
    ) -> int:
        """Update consecutive tool failures for a session; penalize model score if failed."""
        with self._lock:
            if failed:
                self._conn.execute(
                    """
                    UPDATE models
                    SET tool_failures = tool_failures + 1,
                        score = MAX(0.05, score * 0.85)
                    WHERE provider = ? AND model_id = ?
                    """,
                    (provider, model_id),
                )
            sid = (session_id or "").strip()
            if not sid:
                self._conn.commit()
                return 1 if failed else 0
            if requested_model:
                target_key = _sticky_scope_key(sid, requested_model)
                row = self._conn.execute(
                    "SELECT session_id, consecutive_tool_failures FROM session_sticky WHERE session_id = ?",
                    (target_key,),
                ).fetchone()
            else:
                prefix = f"{sid}::"
                row = self._conn.execute(
                    """
                    SELECT session_id, consecutive_tool_failures FROM session_sticky
                    WHERE (session_id = ? OR substr(session_id, 1, ?) = ?) AND provider = ? AND model_id = ?
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (sid, len(prefix), prefix, provider, model_id),
                ).fetchone()
                if row is None:
                    row = self._conn.execute(
                        """
                        SELECT session_id, consecutive_tool_failures FROM session_sticky
                        WHERE session_id = ? OR substr(session_id, 1, ?) = ?
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (sid, len(prefix), prefix),
                    ).fetchone()
                target_key = str(row["session_id"]) if row else sid
            cur = int(row["consecutive_tool_failures"]) if row else 0
            nxt = (cur + 1) if failed else 0
            self._conn.execute(
                """
                UPDATE session_sticky
                SET consecutive_tool_failures = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (nxt, time.time(), target_key),
            )
            self._conn.commit()
            return nxt

    def get_limits_summary(self, *, window_seconds: float = 60.0) -> list[dict[str, Any]]:
        now = time.time()
        min_cutoff = now - window_seconds
        day_cutoff = now - 86400.0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.provider, m.model_id, m.tier, m.is_local, m.n_ctx, m.score,
                       m.total_calls, m.success_calls, m.tool_failures, m.errors_429,
                       m.cooldown_until, m.cooldown_reason,
                       r.remaining_requests, r.remaining_tokens, r.limit_requests, r.limit_tokens,
                       COALESCE(rpm.req_count, 0) AS rpm,
                       COALESCE(rpm.tok_count, 0) AS tpm,
                       COALESCE(day.tok_count, 0) AS daily_tokens
                FROM models m
                LEFT JOIN rate_limits r ON m.provider = r.provider AND m.model_id = r.model_id
                LEFT JOIN (
                    SELECT provider, model_id, COUNT(*) AS req_count, SUM(total_tokens) AS tok_count
                    FROM usage_events
                    WHERE ts >= ?
                    GROUP BY provider, model_id
                ) rpm ON m.provider = rpm.provider AND m.model_id = rpm.model_id
                LEFT JOIN (
                    SELECT provider, model_id, SUM(total_tokens) AS tok_count
                    FROM usage_events
                    WHERE ts >= ?
                    GROUP BY provider, model_id
                ) day ON m.provider = day.provider AND m.model_id = day.model_id
                WHERE m.last_seen_at >= ?
                ORDER BY m.is_local DESC, m.tier ASC, m.cost_prior ASC, m.score DESC
                """,
                (min_cutoff, day_cutoff, now - 86400.0),
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                cd = max(0.0, float(d.get("cooldown_until") or 0.0) - now)
                d["cooldown_remaining_s"] = round(cd, 1)
                out.append(d)
            return out
