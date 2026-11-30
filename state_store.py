"""Ephemeral shared state selection for resident results and rate limits."""

from __future__ import annotations

import os
import tempfile

from cachelib import FileSystemCache, RedisCache


DEPLOYED_ENVIRONMENTS = frozenset({"production", "staging"})


def deployment_environment() -> str:
    """Return the normalized runtime environment used for state guarantees."""
    configured = (os.getenv("DEPLOYMENT_ENV") or "").strip().lower()
    if configured:
        return configured
    legacy_environment = (os.getenv("FLASK_ENV") or "").strip().lower()
    if legacy_environment in DEPLOYED_ENVIRONMENTS:
        return legacy_environment
    if os.getenv("RENDER"):
        return "production"
    return "development"


def shared_state_is_required() -> bool:
    """Deployed web processes must share ephemeral resident and rate-limit state."""
    return bool(os.getenv("RENDER")) or deployment_environment() in DEPLOYED_ENVIRONMENTS


def create_ephemeral_store(default_timeout: int):
    redis_url = (os.getenv("REDIS_URL") or "").strip()
    shared_state_required = shared_state_is_required()
    if redis_url:
        try:
            import redis

            client = redis.Redis.from_url(
                redis_url,
                socket_connect_timeout=2,
                socket_timeout=2,
                health_check_interval=30,
            )
            client.ping()
            return RedisCache(
                host=client,
                default_timeout=default_timeout,
                key_prefix="stayready:",
            )
        except Exception as error:
            if shared_state_required:
                raise RuntimeError("REDIS_URL is configured but shared state could not start.") from error

    if shared_state_required:
        raise RuntimeError(
            "REDIS_URL must be configured for production and staging deployments."
        )

    return FileSystemCache(
        cache_dir=os.path.join(tempfile.gettempdir(), "stayready-resident-state"),
        threshold=1000,
        default_timeout=default_timeout,
    )


def store_backend_name(store) -> str:
    return "redis" if isinstance(store, RedisCache) else "filesystem"


def store_is_ready(store) -> bool:
    probe_key = "readiness-probe"
    try:
        store.set(probe_key, {"ok": True}, timeout=5)
        ready = store.get(probe_key) == {"ok": True}
        store.delete(probe_key)
        return ready
    except Exception:
        return False
