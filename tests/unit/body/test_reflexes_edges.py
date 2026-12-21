"""Tests added after a mutation-testing run on body/reflexes.py.

Each test pins a behaviour the module must have that the main reflexes tests did not observe:
the exact shape of every stop the reflexes send, the Announce keys and fields, the exact boundary
of every window, the state resets of the battery floor, and the dock-result flags the floor is told
(refused / failed / halted). Inputs are the ones the real producers make: the real FakeBodyPort
(same governor as the bridge port), the real ManualClock, the real Reflexes constructor and
BATTERY-event dicts of the shape the link client keeps.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.fake import FakeBodyPort
from aibrain.body.port import limits_from_config
from aibrain.body.reflexes import (
    FLOOR_CRITICAL,
    FLOOR_DOCK,
    FLOOR_NEEDS_HUMAN,
    FLOOR_WARN,
    TOPIC_ANNOUNCE,
    BatteryFloor,
    DockPolicy,
    FloorAction,
    Reflexes,
    Watchdog,
    WatchedPort,
)
from aibrain.core.clock import ManualClock
from aibrain.core.config import BatteryCfg, BrainConfig
from aibrain.core.events import Announce, Origin

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED
T0 = 1_000_000_000_000
CFG = BrainConfig()
LIMITS = limits_from_config(CFG)  # warn 30, dock 25, hard 10


class Sink:
    """Collects Announce events like the bus would deliver them."""

    def __init__(self) -> None:
        self.events: list[Announce] = []

    def __call__(self, topic: str, ev: Announce) -> None:
        assert topic == TOPIC_ANNOUNCE
        self.events.append(ev)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


def batt(pct: float, charging: int = 0) -> dict[str, Any]:
    return {"percent": pct, "charging": charging, "amps": 0.1, "volts": 8.0}


def kinds(actions: tuple[FloorAction, ...]) -> list[str]:
    return [a.kind for a in actions]


def floor() -> BatteryFloor:
    return BatteryFloor(LIMITS, dock_retries=3, retry_after_s=60.0)


def make_rx(
    fake: FakeBodyPort, clock: ManualClock, sink: Sink, cfg: BrainConfig = CFG, **kw: Any
) -> Reflexes:
    return Reflexes(fake, cfg, clock=clock, publish=sink, motion_active=lambda: False, **kw)


# ---- Watchdog ----------


@pytest.mark.parametrize("kw", [{"refire_s": 0.0}, {"stale_s": 0.0}, {"period_s": 0.0}])
def test_watchdog_refuses_zero_with_the_exact_message(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError) as ei:
        Watchdog(lambda _r: None, clock=ManualClock(T0), **kw)
    assert str(ei.value) == "stale_s, period_s and refire_s must be positive"


def test_a_new_watchdog_reports_no_motion_as_false() -> None:
    assert Watchdog(lambda _r: None, clock=ManualClock(T0)).motion is False


def test_refire_happens_at_exactly_the_refire_interval_not_after() -> None:
    clock = ManualClock(T0)
    fires: list[str] = []
    wd = Watchdog(fires.append, clock=clock, refire_s=1.0)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.3)
    assert wd.check() is True
    clock.advance(0.999)
    assert wd.check() is False  # 0.999 s after the fire
    clock.advance(0.001)
    assert wd.check() is True  # exactly refire_s after the fire
    assert len(fires) == 2


def test_the_fire_reason_carries_the_stall_age_in_seconds() -> None:
    clock = ManualClock(T0)
    fires: list[str] = []
    wd = Watchdog(fires.append, clock=clock)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.3)
    assert wd.check() is True
    assert fires == ["watchdog: loop heartbeat stale 0.30s"]


def test_the_watchdog_thread_is_a_daemon_thread() -> None:
    wd = Watchdog(lambda _r: None, clock=ManualClock(T0))
    wd.start()
    try:
        threads = [t for t in threading.enumerate() if t.name == "watchdog"]
        assert len(threads) == 1
        assert threads[0].daemon is True  # a stalled core must still be able to exit
    finally:
        wd.close()


def test_close_waits_one_second_for_the_thread() -> None:
    class SpyThread:
        def __init__(self) -> None:
            self.timeouts: list[float | None] = []

        def join(self, timeout: float | None = None) -> None:
            self.timeouts.append(timeout)

    wd = Watchdog(lambda _r: None, clock=ManualClock(T0))
    spy = SpyThread()
    wd._thread = spy  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    wd.close()
    assert spy.timeouts == [1.0]


def test_a_check_that_raises_does_not_kill_the_watchdog_thread() -> None:
    wd = Watchdog(lambda _r: None, clock=ManualClock(T0), period_s=0.005)
    calls: list[int] = []
    done = threading.Event()

    def flaky() -> bool:
        calls.append(1)
        if len(calls) >= 3:
            done.set()
        raise RuntimeError("check blew up")

    wd.check = flaky  # type: ignore[method-assign]
    wd.start()
    try:
        assert done.wait(5.0), "the thread died after the first failing check"
    finally:
        wd.close()


# ---- WatchedPort passes the exact arguments through ----------


@pytest.mark.asyncio
async def test_watched_port_stop_forwards_reason_and_origin() -> None:
    fake = FakeBodyPort()
    wp = WatchedPort(fake, None)
    assert await wp.stop("owner pressed stop", origin=OWNER) is True
    call = next(c for c in fake.calls if c.name == "stop")
    assert call.args == ("owner pressed stop",) and call.origin is OWNER
    assert await wp.stop("system stop") is True  # the default origin is SYSTEM
    last = [c for c in fake.calls if c.name == "stop"][-1]
    assert last.args == ("system stop",) and last.origin is Origin.SYSTEM


@pytest.mark.asyncio
async def test_watched_port_look_and_express_forward_their_arguments() -> None:
    fake = FakeBodyPort()
    wp = WatchedPort(fake, None)
    await wp.look(origin=OWNER, task_id="look-1")
    look = next(c for c in fake.calls if c.name == "look")
    assert look.args == ("look-1",) and look.origin is OWNER
    await wp.express("wave")
    express = next(c for c in fake.calls if c.name == "express")
    assert express.args == ("wave",)


# ---- BatteryFloor: resets, boundaries, flags ----------


def exhaust_attempts(f: BatteryFloor, pct: float = 20.0) -> tuple[tuple[FloorAction, ...], float]:
    """Run `dock_retries` real attempts; return the next update and its time."""
    now = 0.0
    for _ in range(3):
        acts = f.update(pct, False, False, now)
        assert FLOOR_DOCK in kinds(acts)
        f.dock_done(refused=False, now_s=now + 1.0)
        now += 200.0
    return f.update(pct, False, False, now), now


def test_needs_human_is_a_real_bool_before_after_and_reset() -> None:
    f = floor()
    assert f.needs_human is False
    acts, _ = exhaust_attempts(f)
    assert kinds(acts) == [FLOOR_NEEDS_HUMAN]
    assert f.needs_human is True
    f.update(20.0, True, False, 0.0)  # charging resets everything
    assert f.needs_human is False


def test_the_needs_human_action_carries_the_battery_percent() -> None:
    acts, _ = exhaust_attempts(floor(), 17.0)
    assert acts == (FloorAction(FLOOR_NEEDS_HUMAN, 17.0),)


def test_critical_is_announced_once_while_the_battery_stays_below_hard() -> None:
    f = floor()
    assert kinds(f.update(5.0, False, False, 0.0)) == [FLOOR_WARN, FLOOR_CRITICAL, FLOOR_DOCK]
    f.dock_done(refused=True, now_s=0.0)
    again = f.update(4.0, False, False, 100.0)  # past the retry window: dock again, no repeats
    assert kinds(again) == [FLOOR_DOCK]


def test_the_rearm_margin_boundary_is_exclusive() -> None:
    f = floor()
    assert kinds(f.update(29.0, False, True, 0.0)) == [FLOOR_WARN]
    assert f.update(35.0, False, True, 1.0) == ()  # exactly warn_pct + margin: not re-armed
    assert f.update(29.0, False, True, 2.0) == ()  # so no second warning
    assert f.update(35.1, False, True, 3.0) == ()  # above it: re-armed
    assert kinds(f.update(29.0, False, True, 4.0)) == [FLOOR_WARN]


def test_reaching_the_dock_clears_the_retry_timer() -> None:
    f = floor()
    assert kinds(f.update(20.0, False, True, 0.1)) == [FLOOR_WARN]  # docked: warn only
    # knocked off the dock a moment later: a dock is asked for at once (timer 0.0, not 1.0)
    assert kinds(f.update(20.0, False, False, 0.5)) == [FLOOR_DOCK]


def test_a_refused_dock_waits_the_retry_window_after_now_not_before() -> None:
    f = floor()
    assert FLOOR_DOCK in kinds(f.update(20.0, False, False, 100.0))
    f.dock_done(refused=True, now_s=100.0)
    assert f.update(20.0, False, False, 130.0) == ()  # 30 s into the 60 s window
    assert f.update(20.0, False, False, 159.9) == ()
    assert kinds(f.update(20.0, False, False, 160.0)) == [FLOOR_DOCK]


def test_a_refusal_is_not_a_halted_refusal_unless_it_says_so() -> None:
    f = floor()
    for i in range(5):
        assert f.dock_done(refused=True, now_s=float(i)) == ()  # halted defaults to False


def test_halted_refusals_escalate_once_with_the_last_battery_percent() -> None:
    f = floor()
    f.update(22.0, False, True, 0.0)  # docked: records the percent only
    assert f.dock_done(refused=True, now_s=0.0, halted=True) == ()
    assert f.dock_done(refused=True, now_s=1.0, halted=True) == ()
    got = f.dock_done(refused=True, now_s=2.0, halted=True)
    assert got == (FloorAction(FLOOR_NEEDS_HUMAN, 22.0, halted=True),)
    assert f.dock_done(refused=True, now_s=3.0, halted=True) == ()  # once


def test_the_percent_before_any_reading_is_zero_and_charging_resets_it() -> None:
    f = floor()
    for i in range(2):
        f.dock_done(refused=True, now_s=float(i), halted=True)
    fresh = f.dock_done(refused=True, now_s=2.0, halted=True)
    assert fresh == (FloorAction(FLOOR_NEEDS_HUMAN, 0.0, halted=True),)
    g = floor()
    g.update(20.0, False, False, 0.0)
    g.update(20.0, True, False, 1.0)  # charging: _reset
    for i in range(2):
        g.dock_done(refused=True, now_s=float(i), halted=True)
    after = g.dock_done(refused=True, now_s=2.0, halted=True)
    assert after == (FloorAction(FLOOR_NEEDS_HUMAN, 0.0, halted=True),)


def test_a_reading_without_the_latch_clears_the_halted_refusal_count() -> None:
    f = floor()
    f.update(20.0, False, True, 0.0)
    f.dock_done(refused=True, now_s=0.0, halted=True)
    f.dock_done(refused=True, now_s=1.0, halted=True)
    f.update(20.0, False, True, 2.0)  # the latch is clear (halted defaults to False): count is 0
    assert f.dock_done(refused=True, now_s=3.0, halted=True) == ()  # 1, not 3
    assert f.dock_done(refused=True, now_s=4.0, halted=True) == ()  # 2, not 3
    assert len(f.dock_done(refused=True, now_s=5.0, halted=True)) == 1  # 3: escalates


def test_a_dock_that_was_really_run_clears_the_halted_refusal_count() -> None:
    f = floor()
    f.dock_done(refused=True, now_s=0.0, halted=True)
    f.dock_done(refused=True, now_s=1.0, halted=True)
    assert f.dock_done(refused=False, now_s=2.0) == ()  # an ACKed dock: the latch was clear
    assert f.dock_done(refused=True, now_s=3.0, halted=True) == ()
    assert f.dock_done(refused=True, now_s=4.0, halted=True) == ()
    assert len(f.dock_done(refused=True, now_s=5.0, halted=True)) == 1


# ---- DockPolicy ----------


def test_the_carry_me_announces_have_their_kind_key_stamp_and_trace_id() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    p = DockPolicy(clock, sink)
    p.no_dock_here()
    first = sink.events[0]
    assert (first.kind, first.text_key, first.args) == ("carry_me", "carry_me", {})
    assert first.ts_ns == T0
    assert len(first.trace_id) == 16 and int(first.trace_id, 16) >= 0
    clock.advance(300.0)  # exactly the wait: it escalates
    assert p.tick() is True
    second = sink.events[1]
    assert (second.kind, second.text_key) == ("carry_me_unanswered", "carry_me_unanswered")
    assert second.ts_ns == T0 + 300_000_000_000
    assert second.trace_id != first.trace_id


def test_the_carry_me_wait_is_not_over_one_nanosecond_early() -> None:
    clock = ManualClock(T0)
    p = DockPolicy(clock, Sink())
    p.no_dock_here()
    clock.advance(299.999999999)
    assert p.tick() is False
    clock.advance(0.000000001)
    assert p.tick() is True


def test_waiting_is_a_real_bool_through_ask_escalation_and_answer() -> None:
    clock = ManualClock(T0)
    p = DockPolicy(clock, Sink())
    assert p.waiting is False
    p.no_dock_here()
    assert p.waiting is True
    clock.advance(301.0)
    p.tick()
    assert p.waiting is False
    p.acknowledged()
    assert p.waiting is False
    p.no_dock_here()  # a fresh ask after an answer starts waiting again
    assert p.waiting is True


# ---- Reflexes ----------


@pytest.mark.asyncio
async def test_the_dock_policy_is_kept_and_ticked() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    policy = DockPolicy(clock, sink)
    rx = make_rx(FakeBodyPort(), clock, sink, dock_policy=policy)
    assert rx.dock_policy is policy
    policy.no_dock_here()
    clock.advance(301.0)
    await rx.tick()
    assert sink.kinds() == ["carry_me", "carry_me_unanswered"]


@pytest.mark.asyncio
async def test_the_dock_retry_window_comes_from_the_constructor() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    rx = make_rx(fake, clock, sink, dock_retry_after_s=10.0)
    assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
    fake.link_up = False  # the governor refuses: not an attempt, the retry timer runs
    res = await rx.do_dock()
    assert res is not None and res.ok is False
    fake.link_up = True
    clock.advance(9.0)
    assert rx.on_battery(batt(19.0)) == ()
    clock.advance(2.0)  # 11 s: past the 10 s window, still inside the 60 s default
    assert kinds(rx.on_battery(batt(19.0))) == [FLOOR_DOCK]


@pytest.mark.asyncio
async def test_the_dock_window_comes_from_the_battery_config() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    cfg = BrainConfig(battery=BatteryCfg(dock_timeout_s=30.0))
    rx = make_rx(FakeBodyPort(), clock, sink, cfg)
    assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
    res = await rx.do_dock()
    assert res is not None and res.ok is True
    clock.advance(29.0)
    assert rx.on_battery(batt(19.0)) == ()  # inside the configured 30 s window
    clock.advance(2.0)  # 31 s: past it, inside the 120 s default
    assert kinds(rx.on_battery(batt(19.0))) == [FLOOR_DOCK]


def test_a_charging_battery_event_resets_the_floor() -> None:
    clock = ManualClock(T0)
    rx = make_rx(FakeBodyPort(), clock, Sink())
    assert kinds(rx.on_battery(batt(20.0))) == [FLOOR_WARN, FLOOR_DOCK]
    assert rx.on_battery(batt(20.0, charging=1)) == ()
    assert kinds(rx.on_battery(batt(20.0))) == [FLOOR_WARN, FLOOR_DOCK]  # a new low: all again


def test_a_docked_robot_gets_the_warning_but_no_dock_request() -> None:
    rx = make_rx(FakeBodyPort(docked=True), ManualClock(T0), Sink())
    assert kinds(rx.on_battery(batt(20.0))) == [FLOOR_WARN]


def test_every_floor_action_announces_its_own_key_and_percent() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    rx = make_rx(FakeBodyPort(), clock, sink)
    rx._effect(FloorAction(FLOOR_WARN, 29.6))  # pyright: ignore[reportPrivateUsage]
    rx._effect(FloorAction(FLOOR_CRITICAL, 8.4))  # pyright: ignore[reportPrivateUsage]
    rx._effect(FloorAction(FLOOR_DOCK, 20.0))  # pyright: ignore[reportPrivateUsage]
    rx._effect(FloorAction(FLOOR_NEEDS_HUMAN, 12.6))  # pyright: ignore[reportPrivateUsage]
    rx._effect(FloorAction(FLOOR_NEEDS_HUMAN, 9.0, halted=True))  # pyright: ignore[reportPrivateUsage]
    got = [(e.kind, e.text_key, e.args) for e in sink.events]
    assert got == [
        ("battery_low", "battery_low", {"pct": "30"}),
        ("battery_critical", "battery_critical", {"pct": "8"}),
        ("battery_dock", "battery_dock", {"pct": "20"}),
        ("needs_human", "dock_failed", {"pct": "13"}),
        ("needs_human", "halted_low_battery", {"pct": "9"}),
    ]


@pytest.mark.asyncio
async def test_sync_emergency_stops_with_the_emergency_reason_and_system_origin() -> None:
    class Emergency:
        fire_count = 0

    em = Emergency()
    fake = FakeBodyPort()
    rx = make_rx(fake, ManualClock(T0), Sink(), emergency=em)
    em.fire_count = 1
    assert await rx.sync_emergency() is True
    call = next(c for c in fake.calls if c.name == "stop")
    assert call.args == ("emergency_stop",)
    assert call.origin is Origin.SYSTEM


@pytest.mark.asyncio
async def test_a_dock_interrupted_by_a_base_exception_is_a_refusal_not_an_attempt() -> None:
    class Abort(BaseException):
        pass

    class Aborts(FakeBodyPort):
        async def dock(self, *, origin: Origin, task_id: str, grant: Any = None) -> Any:
            raise Abort()

    sink = Sink()
    rx = make_rx(Aborts(), ManualClock(T0), sink)
    for _ in range(CFG.battery.dock_retries):  # as many as would escalate a halted refusal
        with pytest.raises(Abort):
            await rx.do_dock()
    assert rx.floor.attempts == 0  # initial flags: refused, not failed, not halted
    assert FLOOR_NEEDS_HUMAN not in sink.kinds() and "needs_human" not in sink.kinds()


@pytest.mark.asyncio
async def test_a_stopped_dock_frees_the_short_retry_timer_not_the_long_window() -> None:
    clock = ManualClock(T0)
    fake = FakeBodyPort(hold=True)
    rx = make_rx(fake, clock, Sink())
    assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
    task = asyncio.get_running_loop().create_task(rx.do_dock())
    for _ in range(5):
        await asyncio.sleep(0)
    assert await fake.stop("owner stop", origin=OWNER) is True  # the dock ends "stopped"
    res = await task
    assert res is not None and res.ok is False and res.reason == "stopped"
    assert res.decision is not None and res.decision.allowed  # allowed, then stopped: a failure
    assert rx.floor.attempts == 1
    clock.advance(59.0)
    assert rx.on_battery(batt(19.0)) == ()
    clock.advance(2.0)  # 61 s: past retry_after (60 s), inside the dock window (120 s)
    assert kinds(rx.on_battery(batt(19.0))) == [FLOOR_DOCK]


@pytest.mark.asyncio
async def test_a_dock_that_raises_frees_the_short_retry_timer() -> None:
    class Raises(FakeBodyPort):
        async def dock(self, *, origin: Origin, task_id: str, grant: Any = None) -> Any:
            raise OSError("bridge died")

    clock = ManualClock(T0)
    rx = make_rx(Raises(), clock, Sink())
    assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
    assert await rx.do_dock() is None
    assert rx.floor.attempts == 1
    clock.advance(59.0)
    assert rx.on_battery(batt(19.0)) == ()
    clock.advance(2.0)
    assert kinds(rx.on_battery(batt(19.0))) == [FLOOR_DOCK]


@pytest.mark.asyncio
async def test_a_cancelled_dock_frees_the_short_retry_timer() -> None:
    class Slow(FakeBodyPort):
        async def dock(self, *, origin: Origin, task_id: str, grant: Any = None) -> Any:
            await asyncio.Event().wait()

    clock = ManualClock(T0)
    rx = make_rx(Slow(), clock, Sink())
    assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
    task = asyncio.get_running_loop().create_task(rx.do_dock())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rx.floor.attempts == 1
    clock.advance(59.0)
    assert rx.on_battery(batt(19.0)) == ()
    clock.advance(2.0)
    assert kinds(rx.on_battery(batt(19.0))) == [FLOOR_DOCK]


@pytest.mark.asyncio
async def test_docks_refused_for_the_halted_latch_escalate_with_the_halted_key() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    fake._latch.trip("stop")  # pyright: ignore[reportPrivateUsage]
    rx = make_rx(fake, clock, sink)
    for i in range(3):
        assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
        res = await rx.do_dock()
        assert res is not None and res.ok is False
        assert res.decision is not None and gr.HALTED in res.decision.reasons
        assert rx.floor.attempts == 0  # a refusal is not an attempt
        if i < 2:
            assert "needs_human" not in sink.kinds()
        clock.advance(61.0)
    last = sink.events[-1]
    assert (last.kind, last.text_key, last.args) == (
        "needs_human",
        "halted_low_battery",
        {"pct": "20"},
    )
    assert rx.on_battery(batt(20.0)) == ()  # escalated once: no more docks behind the latch


@pytest.mark.asyncio
async def test_docks_that_ran_and_ended_without_arriving_escalate_with_the_dock_failed_key() -> (
    None
):
    clock = ManualClock(T0)
    sink = Sink()
    cfg = BrainConfig(battery=BatteryCfg(dock_retries=2, dock_timeout_s=30.0))
    rx = make_rx(FakeBodyPort(), clock, sink, cfg)
    for _ in range(2):
        assert FLOOR_DOCK in kinds(rx.on_battery(batt(20.0)))
        res = await rx.do_dock()
        assert res is not None and res.ok is True
        clock.advance(31.0)
    assert kinds(rx.on_battery(batt(20.0))) == [FLOOR_NEEDS_HUMAN]
    last = sink.events[-1]
    assert (last.kind, last.text_key, last.args) == ("needs_human", "dock_failed", {"pct": "20"})
