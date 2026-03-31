"""Simple request rate limiting utility."""

from __future__ import annotations

import time


class RateLimiter:
    """Throttle repeated operations to a minimum interval."""

    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self._last_run = 0.0

    def wait(self) -> None:
        """Sleep long enough to maintain the configured minimum interval."""
        now = time.monotonic()
        elapsed = now - self._last_run
        remaining = self.delay_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_run = time.monotonic()
