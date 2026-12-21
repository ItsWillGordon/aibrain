"""In-process event bus with per-topic drop policies, a safety lane and supervised tasks.

The bus is notification only. A stop emitter calls EmergencyStop.fire() directly BEFORE publishing;
nothing on the stop path waits for, or depends on, this module.

Threading: `publish` and `Subscription` are LOOP-ONLY (asyncio.Event). Code on another thread
(status page, EmergencyStop thread) must call `publish_threadsafe`, which hops onto the loop.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any

from aibrain.core.clock import Clock
from aibrain.core.events import SAFETY_EVENTS

_log = logging.getLogger("aibrain.core.bus")


@dataclass(frozen=True)
class Policy:
    """A bounded lane: when it is full the oldest item is evicted. There is one eviction rule;
    the three names below differ only in capacity and in what they say about the topic."""

    capacity: int

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError("capacity must be >= 1")


LATEST_WINS = Policy(1)  # state topics: only the newest value matters


def RING(n: int) -> Policy:
    """A stream (audio): keeps the newest `n` items. Same eviction as DROP_OLDEST."""
    return Policy(n)


def DROP_OLDEST(n: int) -> Policy:
    """A queue of `n` events that evicts the oldest item when full."""
    return Policy(n)


DEFAULT_POLICY = DROP_OLDEST(256)


class SubscriptionClosed(Exception):
    """Raised by `Subscription.get` once the subscription is closed and drained."""


class Subscription:
    """One subscriber: an unbounded safety lane (served first) plus a bounded normal lane."""

    def __init__(self, bus: Bus, topic: str, policy: Policy) -> None:
        self._bus = bus
        self._topic = topic
        self._policy = policy
        self._safety: deque[Any] = deque()
        self._normal: deque[Any] = deque()
        self._wake = asyncio.Event()
        self._closed = False

    def _put(self, event: Any) -> int:
        """Queue an event; returns the number of normal items dropped (0 for the safety lane)."""
        if isinstance(event, SAFETY_EVENTS):
            self._safety.append(event)
            self._wake.set()
            return 0
        dropped = 0
        if len(self._normal) >= self._policy.capacity:
            self._normal.popleft()
            dropped = 1
        self._normal.append(event)
        self._wake.set()
        return dropped

    def pending(self) -> int:
        return len(self._safety) + len(self._normal)

    def get_nowait(self) -> Any:
        """Next event, safety lane first. Raises IndexError when empty."""
        if self._safety:
            return self._safety.popleft()
        return self._normal.popleft()

    async def get(self) -> Any:
        while True:
            if self._safety or self._normal:
                return self.get_nowait()
            if self._closed:
                raise SubscriptionClosed(self._topic)
            self._wake.clear()
            await self._wake.wait()

    def close(self) -> None:
        self._closed = True
        self._bus._detach(self._topic, self)  # pyright: ignore[reportPrivateUsage]
        self._wake.set()


class Bus:
    """Topic bus. Stop and Resume ride the unbounded safety lane and are never dropped."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._policies: dict[str, Policy] = {}
        self._subs: dict[str, list[Subscription]] = {}
        self._drops: dict[str, int] = {}
        self._last_ns: dict[str, int] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_policy(self, topic: str, policy: Policy) -> None:
        """Set the drop policy for subscriptions created on `topic` from now on."""
        self._policies[topic] = policy

    def policy(self, topic: str) -> Policy:
        return self._policies.get(topic, DEFAULT_POLICY)

    def publish(self, topic: str, event: Any) -> None:
        self._last_ns[topic] = self.clock.monotonic_ns()
        for sub in tuple(self._subs.get(topic, ())):
            dropped = sub._put(event)  # pyright: ignore[reportPrivateUsage]
            if dropped:
                self._drops[topic] = self._drops.get(topic, 0) + dropped

    def publish_threadsafe(self, topic: str, event: Any) -> None:
        """Publish from any thread; delivery happens on the loop that first called `subscribe`.

        Raises RuntimeError (never queues silently) when no loop is bound yet or the bound loop is
        stopped or closed. A loop that stops after this check can still drop the callback: the bus
        is notification only, and the stop path never depends on it.
        """
        loop = self._loop
        if loop is None:
            raise RuntimeError("publish_threadsafe needs a subscriber to have bound the loop")
        if loop.is_closed() or not loop.is_running():
            raise RuntimeError("publish_threadsafe: the bus loop is not running")
        loop.call_soon_threadsafe(self.publish, topic, event)

    async def subscribe(self, topic: str) -> Subscription:
        """Subscribe on the running loop. The first call binds the bus to that loop for good."""
        running = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = running
        elif self._loop is not running:
            raise RuntimeError("bus is bound to another event loop (the first subscriber's)")
        sub = Subscription(self, topic, self.policy(topic))
        self._subs.setdefault(topic, []).append(sub)
        return sub

    def drops(self) -> dict[str, int]:
        """Drop counters per topic (copy)."""
        return dict(self._drops)

    def last_publish_ns(self, topic: str) -> int | None:
        return self._last_ns.get(topic)

    def _detach(self, topic: str, sub: Subscription) -> None:
        subs = self._subs.get(topic, [])
        if sub in subs:
            subs.remove(sub)


_TASKS: set[asyncio.Task[Any]] = set()


def spawn(name: str, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """The only sanctioned way to start a free-standing task; failures are logged and re-raised."""

    async def _run() -> Any:
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("task %s failed", name)
            raise

    task = asyncio.create_task(_run(), name=name)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    # A task cancelled before its first step never awaits `coro` ("coroutine ... was never
    # awaited"). Closing it once the task is done is a no-op for a coroutine that ran.
    task.add_done_callback(lambda _t: coro.close())
    return task
