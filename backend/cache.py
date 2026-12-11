"""Redis cache layer with transparent in-memory TTL fallback for local dev/tests."""

import json
import logging
import time
from typing import Any, Optional

from backend.config import get_settings

logger = logging.getLogger("finsight.cache")


class CacheClient:
    """Caches JSON-serializable payloads in Redis when configured, else in-process dict."""

    def __init__(self, redis_url: str = ""):
        self._memory: dict[str, tuple[float, str]] = {}
        self._redis = None
        if redis_url:
            try:
                import redis

                client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
                client.ping()
                self._redis = client
                logger.info("Connected to Redis cache")
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-memory cache", exc)

    @property
    def is_redis_connected(self) -> bool:
        if self._redis is None:
            return False
        try:
            return bool(self._redis.ping())
        except Exception:
            return False

    def get_json(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw is not None else None
            except Exception as exc:
                logger.warning("Redis GET error for %s: %s", key, exc)

        entry = self._memory.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.time() > expires_at:
            self._memory.pop(key, None)
            return None
        return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 600) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, raw)
                return
            except Exception as exc:
                logger.warning("Redis SETEX error for %s: %s", key, exc)

        self._memory[key] = (time.time() + ttl_seconds, raw)


_cache_instance: Optional[CacheClient] = None


def get_cache() -> CacheClient:
    """Return singleton CacheClient configured from environment."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheClient(get_settings().redis_url)
    return _cache_instance
