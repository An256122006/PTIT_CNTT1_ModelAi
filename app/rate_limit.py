"""In-memory sliding-window per-key rate limiter."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    """Simple sliding window rate limiter keyed by API-key fingerprint."""

    def __init__(self, requests_per_minute: int = 60, window_seconds: float = 60.0) -> None:
        self.limit = max(0, requests_per_minute)
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> Tuple[bool, int, int, int]:
        """Return (allowed, limit, remaining, retry_after_seconds)."""
        if self.limit <= 0:
            return True, 0, 0, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self.window_seconds) - now))
                return False, self.limit, 0, retry_after

            bucket.append(now)
            remaining = max(0, self.limit - len(bucket))
            return True, self.limit, remaining, 0
