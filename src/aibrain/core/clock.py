"""Injectable clock: real time in production, a deterministic manual clock in tests."""

from __future__ import annotations

import asyncio
import heapq
import time
from typing import Protocol

_NS = 1_000_000_000


class Clock(Protocol):
    """Time source. Every timer in the core goes through this, never `time` directly."""

    def monotonic_ns(self) -> int: ...

    def time_ns(self) -> int: ...

    async def sleep(self, s: float) -> None: ...


class SystemClock:
    """The real clock."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def time_ns(self) -> int:
        return time.time_ns()

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(s)


class ManualClock:
    """A clock that only moves when `advance` is called; sleepers wake in due-time order."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns
        self._seq = 0
        self._sleepers: list[tuple[int, int, asyncio.Future[None]]] = []

    def monotonic_ns(self) -> int:
        return self._now

    def time_ns(self) -> int:
        return self._now

    async def sleep(self, s: float) -> None:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._seq += 1
        heapq.heappush(self._sleepers, (self._now + round(s * _NS), self._seq, fut))
        await fut

    def advance(self, s: float) -> None:
        """Move time forward by `s` seconds, waking each sleeper that became due, earliest first."""
        target = self._now + round(s * _NS)
        while self._sleepers and self._sleepers[0][0] <= target:
            due, _, fut = heapq.heappop(self._sleepers)
            self._now = max(self._now, due)
            if not fut.done():
                fut.set_result(None)
        self._now = target

    def pending(self) -> int:
        """Number of sleepers still waiting."""
        return len(self._sleepers)
