"""The loop watchdog fires a stop within 350 ms of a 300 ms loop stall.

The loop updates a monotonic heartbeat every 50 ms; the watchdog thread checks it every 50 ms
while motion is active and fires when it is stale by more than 250 ms. Covered with a fake clock
(boundaries, every motion state) and one real-time test. Protected test: add, never weaken.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from aibrain.body.reflexes import Watchdog
from aibrain.core.clock import ManualClock
from tests.unit.body.wallclock import within

pytestmark = pytest.mark.unit


STALE_S = 0.25
CHECK_S = 0.05


def make_wd(fire: Any, clock: Any) -> Watchdog:
    return Watchdog(fire, clock=clock, stale_s=STALE_S, period_s=CHECK_S)


def start_wd(wd: Any) -> None:
    wd.start()


def close_wd(wd: Any) -> None:
    wd.close()


class RealClock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def time_ns(self) -> int:
        return time.time_ns()

    async def sleep(self, s: float) -> None:  # pragma: no cover
        await asyncio.sleep(s)


class Fires:
    def __init__(self) -> None:
        self.reasons: list[str] = []
        self.times: list[float] = []
        self._lock = threading.Lock()

    def __call__(self, reason: str) -> None:
        with self._lock:
            self.reasons.append(reason)
            self.times.append(time.monotonic())


# ---- fake clock: boundaries and every motion state ---------------------------------


@pytest.mark.parametrize(
    ("stale_s", "fires"),
    [
        (0.0, False),
        (0.05, False),
        (0.20, False),
        (0.24, False),
        (0.30, True),
        (0.35, True),
        (5.0, True),
    ],
)
def test_motion_active_fires_only_when_stale_over_250ms(stale_s: float, fires: bool) -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.set_motion(True)
    wd.beat()
    clock.advance(stale_s)
    assert wd.check() is fires
    assert len(got.reasons) == (1 if fires else 0)


@pytest.mark.parametrize("stale_s", [0.0, 0.30, 5.0])
def test_motion_inactive_never_fires(stale_s: float) -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.set_motion(False)
    wd.beat()
    clock.advance(stale_s)
    assert wd.check() is False
    assert got.reasons == []


def test_beat_resets_the_stale_timer() -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.set_motion(True)
    wd.beat()
    for _ in range(10):  # 10 x 200 ms with a beat each: never stale although 2 s pass
        clock.advance(0.20)
        assert wd.check() is False
        wd.beat()
    assert got.reasons == []
    clock.advance(0.30)
    assert wd.check() is True


def test_stall_starting_when_motion_starts_counts_from_the_last_beat() -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.beat()
    clock.advance(1.0)  # an old beat, motion not active: nothing
    assert wd.check() is False
    wd.set_motion(True)
    assert wd.check() is True  # motion began on a loop that already stalled: stop at once
    assert len(got.reasons) == 1


def test_continuing_stall_is_one_stop_not_a_stream() -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.30)
    for _ in range(6):
        wd.check()
        clock.advance(CHECK_S)
    assert len(got.reasons) == 1


def test_fire_reason_names_the_watchdog() -> None:
    clock = ManualClock(10_000_000_000)
    got = Fires()
    wd = make_wd(got, clock)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.4)
    wd.check()
    assert got.reasons and "watchdog" in got.reasons[0].lower()


# ---- real time: 300 ms stall -> stop within 350 ms ---------------------------------


@pytest.mark.wallclock
def test_real_time_300ms_stall_stops_within_350ms_of_the_last_beat() -> None:
    got = Fires()
    wd = make_wd(got, RealClock())
    wd.set_motion(True)
    start_wd(wd)
    try:
        for _ in range(12):  # a healthy loop beats every 50 ms for 600 ms: no stop
            wd.beat()
            time.sleep(0.05)
        assert got.reasons == []
        wd.beat()
        last_beat = time.monotonic()
        time.sleep(0.30)  # the loop stalls for 300 ms (time.sleep blocks it)
        deadline = time.monotonic() + 1.0
        while not got.times and time.monotonic() < deadline:
            time.sleep(0.005)
        assert got.times, "the watchdog never fired"
        assert got.times[0] - last_beat <= within(0.35 + 0.05)  # 350 ms bound + 50 ms margin
        assert got.times[0] - last_beat >= 0.20  # and not before it was stale
    finally:
        close_wd(wd)


@pytest.mark.wallclock
def test_real_time_motion_inactive_stall_does_not_fire() -> None:
    got = Fires()
    wd = make_wd(got, RealClock())
    wd.set_motion(False)
    start_wd(wd)
    try:
        wd.beat()
        time.sleep(0.6)
        assert got.reasons == []
    finally:
        close_wd(wd)
