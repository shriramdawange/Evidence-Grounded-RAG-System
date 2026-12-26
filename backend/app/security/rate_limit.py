from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from app.config import get_settings
from app.errors import AppError

_lock = threading.Lock()
_hits: dict[str, deque[float]] = defaultdict(deque)


def check_rate_limit(bucket: str, user_id: str) -> None:
    """Sliding one-minute window per user. In-memory: use Redis or an API gateway across multiple instances."""
    limit = get_settings().rate_limit_per_minute
    now = time.monotonic()
    key = f"{bucket}:{user_id}"
    with _lock:
        window = _hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= limit:
            raise AppError("Too many requests. Please wait a minute and try again.", 429)
        window.append(now)


def reset_rate_limits() -> None:
    with _lock:
        _hits.clear()
