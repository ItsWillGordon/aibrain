"""Reflexes: watchdog, battery floor, stale-telemetry stop, WatchedPort, FakeBodyPort.

The battery and telemetry inputs have the shapes the real client keeps (a BATTERY-event dict
``{"percent": n, "charging": 0|1}``); the reflexes are also run over the real BridgeBodyPort so a
refusal or a stop is the real one. The watchdog timing conditions live in the pair file
(tests/unit/safety/test_watchdog_stall_stop.py); this file holds the state machines.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import threading
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.command_log import CommandLog
from aibrain.body.fake import FakeBodyPort
from aibrain.body.link_api import ClientState
from aibrain.body.port import BodyPort, BridgeBodyPort, limits_from_config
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
    run_heartbeat,
)
from aibrain.core.clock import ManualClock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Announce, Origin
from aibrain.core.state import SessionState

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED
T0 = 1_000_000_000_000
CFG = BrainConfig()
LIMITS = limits_from_config(CFG)  # warn 30, dock 25, hard 10 (config defaults)


class Sink:
    """Collects Announce events like the bus would deliver them."""

    def __init__(self) -> None:
        self.events: list[Announce] = []
        self.fail = False

    def __call__(self, topic: str, ev: Announce) -> None:
        assert topic == TOPIC_ANNOUNCE
        if self.fail:
            raise RuntimeError("bus down")
        self.events.append(ev)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


# ---- Watchdog beyond the pair file ----------


def make_wd(clock: ManualClock, fires: list[str], **kw: Any) -> Watchdog:
    return Watchdog(fires.append, clock=clock, **kw)


def test_a_long_stall_is_announced_again_every_refire_interval_and_a_beat_rearms() -> None:
    clock = ManualClock(T0)
    fires: list[str] = []
    wd = make_wd(clock, fires, refire_s=1.0)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.3)
    assert wd.check() is True
    clock.advance(0.9)
    assert wd.check() is False  # 0.9 s after the fire: not yet
    clock.advance(0.2)
    assert wd.check() is True  # 1.1 s after the first fire
    assert len(fires) == 2
    wd.beat()
    assert wd.check() is False  # re-armed
    clock.advance(0.3)
    assert wd.check() is True
    assert len(fires) == 3


def test_exactly_the_stale_limit_does_not_fire_and_just_over_does() -> None:
    clock = ManualClock(T0)
    fires: list[str] = []
    wd = make_wd(clock, fires)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.25)
    assert wd.check() is False
    clock.advance(0.001)
    assert wd.check() is True


def test_a_raising_callback_does_not_escape_check() -> None:
    clock = ManualClock(T0)

    def boom(reason: str) -> None:
        raise RuntimeError(reason)

    wd = Watchdog(boom, clock=clock)
    wd.set_motion(True)
    wd.beat()
    clock.advance(0.5)
    assert wd.check() is True


@pytest.mark.parametrize("kw", [{"stale_s": 0.0}, {"period_s": 0.0}, {"refire_s": -1.0}])
def test_watchdog_refuses_non_positive_parameters(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Watchdog(lambda _r: None, clock=ManualClock(T0), **kw)


def test_start_twice_is_one_thread_and_close_joins_it() -> None:
    wd = Watchdog(lambda _r: None, clock=ManualClock(T0))
    wd.start()
    wd.start()
    assert sum(1 for t in threading.enumerate() if t.name == "watchdog") == 1
    wd.close()
    wd.close()
    assert not any(t.name == "watchdog" for t in threading.enumerate())


@pytest.mark.asyncio
async def test_heartbeat_beats_every_period_on_the_injected_clock() -> None:
    clock = ManualClock(T0)
    fires: list[str] = []
    wd = make_wd(clock, fires)
    wd.set_motion(True)
    task = asyncio.get_running_loop().create_task(run_heartbeat(wd, clock, 0.05))
    try:
        for _ in range(40):  # 2 s on the manual clock, a beat every 50 ms
            await asyncio.sleep(0)
            clock.advance(0.05)
            await asyncio.sleep(0)
            assert wd.check() is False
        assert fires == []
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    clock.advance(0.3)
    assert wd.check() is True  # the heartbeat stopped: the stall is seen


# ---- WatchedPort ----------


@pytest.mark.asyncio
async def test_watched_port_flags_motion_for_every_motion_kind_and_clears_it() -> None:
    clock = ManualClock(T0)
    fake = FakeBodyPort(hold=True)
    fires: list[str] = []
    wd = make_wd(clock, fires)
    wp = WatchedPort(fake, wd)
    calls: list[Any] = [
        lambda: wp.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="d"),
        lambda: wp.turn_toward(10.0, origin=OWNER, task_id="t"),
        lambda: wp.dock(origin=OWNER, task_id="k"),
    ]
    fake.session = SessionState.ENGAGED
    for call in calls:
        assert not wp.motion_active and not wd.motion
        task = asyncio.get_running_loop().create_task(call())
        for _ in range(5):
            await asyncio.sleep(0)
        assert wp.motion_active and wd.motion, call
        fake.release()
        res = await task
        assert res.ok is True
        assert not wp.motion_active and not wd.motion


@pytest.mark.asyncio
async def test_watched_port_undock_is_motion_too() -> None:
    fake = FakeBodyPort(hold=True, session=SessionState.IDLE_DOCKED, docked=True, charging=True)
    # IDLE_DOCKED refuses undock: a refused command never counts as motion for long
    wd = make_wd(ManualClock(T0), [])
    wp = WatchedPort(fake, wd)
    res = await wp.undock(origin=OWNER, task_id="u")
    assert res.ok is False
    assert not wp.motion_active and not wd.motion


@pytest.mark.asyncio
async def test_stop_passes_through_while_moving_and_ends_the_motion() -> None:
    fake = FakeBodyPort(hold=True)
    wd = make_wd(ManualClock(T0), [])
    wp = WatchedPort(fake, wd)
    task = asyncio.get_running_loop().create_task(
        wp.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="d")
    )
    for _ in range(5):
        await asyncio.sleep(0)
    assert wp.motion_active
    assert await wp.stop("test") is True
    res = await task
    assert res.ok is False and res.reason == "stopped"
    assert not wd.motion and fake.halted


@pytest.mark.asyncio
async def test_watched_port_clears_motion_when_the_inner_port_raises() -> None:
    class Boom(FakeBodyPort):
        async def drive(self, *a: Any, **k: Any) -> Any:
            raise OSError("boom")

    wd = make_wd(ManualClock(T0), [])
    wp = WatchedPort(Boom(), wd)
    with pytest.raises(OSError):
        await wp.drive(0.1, 0.0, 0.2, origin=OWNER, task_id="d")
    assert not wp.motion_active and not wd.motion


@pytest.mark.asyncio
async def test_two_overlapping_motions_keep_motion_on_until_both_end() -> None:
    fake = FakeBodyPort(hold=True)
    wd = make_wd(ManualClock(T0), [])
    wp = WatchedPort(fake, wd)
    loop = asyncio.get_running_loop()
    a = loop.create_task(wp.dock(origin=OWNER, task_id="a"))
    for _ in range(5):
        await asyncio.sleep(0)
    b = loop.create_task(wp.drive(0.1, 0.0, 0.2, origin=OWNER, task_id="b"))  # refused: busy
    await b
    assert wp.motion_active and wd.motion  # the dock still runs
    fake.release()
    await a
    assert not wd.motion


# ---- BatteryFloor: every tier, the boundaries, the retry rule ----------

FLOOR_KW = {"dock_retries": 3, "retry_after_s": 60.0}


def floor() -> BatteryFloor:
    return BatteryFloor(LIMITS, **FLOOR_KW)


@pytest.mark.parametrize(
    ("pct", "want"),
    [
        (100.0, []),
        (36.0, []),
        (30.1, []),
        (30.0, [FLOOR_WARN]),  # warn_pct is inclusive
        (26.0, [FLOOR_WARN]),
        (25.1, [FLOOR_WARN]),
        (25.0, [FLOOR_WARN, FLOOR_DOCK]),  # dock_pct is inclusive
        (10.0, [FLOOR_WARN, FLOOR_DOCK]),  # hard_pct itself is still "dock"
        (9.9, [FLOOR_WARN, FLOOR_CRITICAL, FLOOR_DOCK]),
        (0.0, [FLOOR_WARN, FLOOR_CRITICAL, FLOOR_DOCK]),
        (None, []),
        (math.nan, []),
        (-1.0, []),
        (101.0, []),
    ],
)
def test_first_reading_in_every_tier(pct: float | None, want: list[str]) -> None:
    got = floor().update(pct, False, False, 0.0)
    assert [a.kind for a in got] == want


@pytest.mark.parametrize("charging", [True, False, None])
@pytest.mark.parametrize("docked", [True, False, None])
@pytest.mark.parametrize("pct", [80.0, 28.0, 20.0, 5.0])
def test_charging_and_docked_switches(
    pct: float, docked: bool | None, charging: bool | None
) -> None:
    got = [a.kind for a in floor().update(pct, charging, docked, 0.0)]
    if charging is True:
        assert got == []  # on the charger nothing is needed
        return
    expect_dock = pct <= 25.0 and docked is not True
    assert (FLOOR_DOCK in got) is expect_dock
    assert (FLOOR_WARN in got) is (pct <= 30.0)
    assert (FLOOR_CRITICAL in got) is (pct < 10.0)


def test_warn_and_critical_fire_once_and_rearm_only_well_above_warn() -> None:
    f = floor()
    assert [a.kind for a in f.update(29.0, False, False, 0.0)] == [FLOOR_WARN]
    assert f.update(28.0, False, False, 1.0) == ()
    assert f.update(34.0, False, False, 2.0) == ()  # inside the 5 % margin: still armed off
    assert f.update(29.0, False, False, 3.0) == ()  # so no second warning
    assert f.update(36.0, False, False, 4.0) == ()  # above warn + margin: re-armed
    assert [a.kind for a in f.update(29.0, False, False, 5.0)] == [FLOOR_WARN]


def test_charging_resets_the_floor() -> None:
    f = floor()
    f.update(20.0, False, False, 0.0)
    f.dock_done(refused=False, now_s=1.0)
    assert f.attempts == 1
    f.update(21.0, True, True, 2.0)
    assert f.attempts == 0 and not f.needs_human
    assert FLOOR_WARN in [a.kind for a in f.update(20.0, False, False, 3.0)]


def test_dock_waits_for_the_result_and_the_retry_window() -> None:
    f = floor()
    assert FLOOR_DOCK in [a.kind for a in f.update(20.0, False, False, 0.0)]
    assert f.update(20.0, False, False, 5.0) == ()  # still in flight
    f.dock_done(refused=False, now_s=10.0)
    assert f.update(19.0, False, False, 129.9) == ()  # inside dock_timeout_s (120) of the ACK
    assert [a.kind for a in f.update(19.0, False, False, 130.0)] == [FLOOR_DOCK]
    f.dock_done(refused=False, now_s=130.0, failed=True)  # an errored dock frees the 60 s timer
    assert f.update(19.0, False, False, 189.9) == ()
    assert [a.kind for a in f.update(19.0, False, False, 190.0)] == [FLOOR_DOCK]


def test_after_dock_retries_attempts_one_needs_human_and_no_more_docks() -> None:
    f = floor()
    now = 0.0
    docks = 0
    kinds: list[str] = []
    for _ in range(12):
        for a in f.update(20.0, False, False, now):
            kinds.append(a.kind)
            if a.kind == FLOOR_DOCK:
                docks += 1
                f.dock_done(refused=False, now_s=now + 1.0)
        now += 61.0
    assert docks == 3  # dock_retries
    assert kinds.count(FLOOR_NEEDS_HUMAN) == 1
    assert f.needs_human


def test_a_refused_dock_is_not_an_attempt() -> None:
    f = floor()
    now = 0.0
    docks = 0
    for _ in range(10):
        for a in f.update(20.0, False, False, now):
            if a.kind == FLOOR_DOCK:
                docks += 1
                f.dock_done(refused=True, now_s=now)
        now += 61.0
    assert docks == 10 and f.attempts == 0 and not f.needs_human


def test_property_never_more_than_dock_retries_docks_between_resets() -> None:
    """Sweep a battery curve down and up: every FLOOR_DOCK is followed by a result; between two
    charging resets there are at most dock_retries docks."""
    f = floor()
    now = 0.0
    docks = 0
    for step in range(400):
        pct = max(0.0, 40.0 - step * 0.2)
        charging = step in (250, 251)
        for a in f.update(pct, charging, False, now):
            if a.kind == FLOOR_DOCK:
                docks += 1
                f.dock_done(refused=False, now_s=now + 0.5)
        if charging:
            assert docks <= 3
            docks = 0
        now += 61.0
    assert docks <= 3


# ---- DockPolicy ----------


def test_no_dock_here_asks_once_then_escalates_after_five_minutes_unless_answered() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    p = DockPolicy(clock, sink)
    assert p.tick() is False
    p.no_dock_here()
    p.no_dock_here()  # a second ask changes nothing
    assert sink.kinds() == ["carry_me"] and p.waiting
    clock.advance(299.9)
    assert p.tick() is False
    clock.advance(0.2)
    assert p.tick() is True
    assert p.tick() is False
    assert sink.kinds() == ["carry_me", "carry_me_unanswered"] and not p.waiting


def test_an_answer_cancels_the_escalation_and_a_new_ask_starts_over() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    p = DockPolicy(clock, sink)
    p.no_dock_here()
    clock.advance(200.0)
    p.acknowledged()
    clock.advance(400.0)
    assert p.tick() is False
    p.no_dock_here()
    assert sink.kinds() == ["carry_me", "carry_me"]
    clock.advance(301.0)
    assert p.tick() is True


def test_a_failing_publisher_never_breaks_the_policy() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    sink.fail = True
    p = DockPolicy(clock, sink)
    p.no_dock_here()
    clock.advance(301.0)
    assert p.tick() is True


# ---- Reflexes over the fake port ----------


class FakeEmergency:
    def __init__(self) -> None:
        self.fire_count = 0


def make_reflexes(
    fake: FakeBodyPort, clock: ManualClock, sink: Sink, **kw: Any
) -> tuple[Reflexes, Any]:
    active: list[bool] = [False]
    rx = Reflexes(fake, CFG, clock=clock, publish=sink, motion_active=lambda: active[0], **kw)
    return rx, active


def batt(pct: float, charging: int = 0) -> dict[str, Any]:
    return {"percent": pct, "charging": charging, "amps": 0.1, "volts": 8.0}


def test_on_battery_refreshes_the_port_and_announces_the_floor_steps() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    rx, _ = make_reflexes(fake, clock, sink)
    assert rx.on_battery(batt(80.0)) == ()
    assert fake.battery_notes == 1 and sink.events == []
    rx.on_battery(batt(30.0))
    assert sink.kinds() == ["battery_low"]
    assert sink.events[0].text_key == "battery_low" and sink.events[0].args == {"pct": "30"}
    rx.on_battery(batt(24.0))
    assert sink.kinds() == ["battery_low", "battery_dock"]
    rx.on_battery(batt(9.0))
    assert "battery_critical" in sink.kinds()
    assert fake.battery_notes == 4


def test_on_battery_with_garbage_changes_nothing_but_the_age() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    rx, _ = make_reflexes(fake, clock, sink)
    for doc in (None, {}, {"percent": "20"}, {"percent": True}, {"percent": math.inf}):
        assert rx.on_battery(doc) == ()
    assert sink.events == [] and fake.battery_notes == 5


def test_on_telemetry_feeds_the_port() -> None:
    fake = FakeBodyPort(telemetry_age_s=9.0)
    rx, _ = make_reflexes(fake, ManualClock(T0), Sink())
    rx.on_telemetry()
    assert fake.telemetry_notes == 1 and fake.telemetry_age_s == 0.0


@pytest.mark.asyncio
async def test_dock_request_goes_through_the_governor_with_the_system_origin() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    rx, _ = make_reflexes(fake, clock, sink)
    rx.on_battery(batt(20.0))
    res = await rx.do_dock()
    assert res is not None and res.ok is True
    call = next(c for c in fake.calls if c.name == "dock")
    assert call.origin is Origin.SYSTEM and call.args == ("battery_floor",)
    assert rx.floor.attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup",
    [
        lambda f: setattr(f, "session", SessionState.HALTED),
        lambda f: f._latch.trip("stop"),  # pyright: ignore[reportPrivateUsage]
        lambda f: setattr(f, "link_up", False),
        lambda f: setattr(f, "telemetry_age_s", 9.0),
        lambda f: setattr(f, "docked", True),
    ],
    ids=["session_halted", "latch", "link_down", "stale_telemetry", "already_docked"],
)
async def test_a_dock_the_governor_refuses_is_not_an_attempt(setup: Any) -> None:
    fake = FakeBodyPort()
    rx, _ = make_reflexes(fake, ManualClock(T0), Sink())
    rx.on_battery(batt(20.0))
    setup(fake)
    res = await rx.do_dock()
    assert res is not None and res.ok is False and res.decision is not None
    assert not res.decision.allowed
    assert rx.floor.attempts == 0


@pytest.mark.asyncio
async def test_a_dock_that_raises_counts_as_an_attempt_and_cancellation_does_not_leak() -> None:
    class Raises(FakeBodyPort):
        async def dock(self, *, origin: Origin, task_id: str, grant: Any = None) -> Any:
            raise OSError("bridge died")

    rx, _ = make_reflexes(Raises(), ManualClock(T0), Sink())
    rx.on_battery(batt(20.0))
    assert await rx.do_dock() is None
    assert rx.floor.attempts == 1

    class Slow(FakeBodyPort):
        async def dock(self, *, origin: Origin, task_id: str, grant: Any = None) -> Any:
            await asyncio.Event().wait()

    rx2, _ = make_reflexes(Slow(), ManualClock(T0), Sink())
    rx2.on_battery(batt(20.0))
    task = asyncio.get_running_loop().create_task(rx2.do_dock())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rx2.floor.attempts == 1  # the request had gone out; the floor is not left "in flight"
    assert rx2.on_battery(batt(19.0)) == ()  # inside the retry window


@pytest.mark.asyncio
@pytest.mark.parametrize("motion", [True, False])
@pytest.mark.parametrize(
    ("age", "stale"),
    [(None, True), (0.0, False), (2.9, False), (3.0, False), (3.01, True), (60.0, True)],
)
async def test_stale_telemetry_stops_only_during_motion(
    motion: bool, age: float | None, stale: bool
) -> None:
    fake = FakeBodyPort(telemetry_age_s=age)
    rx, active = make_reflexes(fake, ManualClock(T0), Sink())
    active[0] = motion
    stopped = await rx.check_telemetry()
    assert stopped is (motion and stale)
    assert fake.halted is (motion and stale)
    assert ("stop" in fake.names()) is (motion and stale)
    if stopped:
        call = next(c for c in fake.calls if c.name == "stop")
        assert call.args == ("stale_telemetry",) and call.origin is Origin.SYSTEM


@pytest.mark.asyncio
async def test_sync_emergency_trips_the_latch_once_per_burst() -> None:
    fake = FakeBodyPort()
    em = FakeEmergency()
    rx, _ = make_reflexes(fake, ManualClock(T0), Sink(), emergency=em)
    assert await rx.sync_emergency() is False and not fake.halted
    em.fire_count = 1
    assert await rx.sync_emergency() is True
    assert fake.halted and fake.names().count("stop") == 1
    assert await rx.sync_emergency() is False
    em.fire_count = 2
    assert await rx.sync_emergency() is True
    assert fake.names().count("stop") == 2


@pytest.mark.asyncio
async def test_sync_emergency_ignores_bursts_before_the_reflexes_started() -> None:
    fake = FakeBodyPort()
    em = FakeEmergency()
    em.fire_count = 4
    rx, _ = make_reflexes(fake, ManualClock(T0), Sink(), emergency=em)
    assert await rx.sync_emergency() is False


@pytest.mark.asyncio
async def test_sync_emergency_never_clears_a_halt() -> None:
    fake = FakeBodyPort()
    em = FakeEmergency()
    rx, _ = make_reflexes(fake, ManualClock(T0), Sink(), emergency=em)
    em.fire_count = 1
    await rx.tick()
    assert fake.halted
    await rx.tick()
    assert fake.halted  # only port.resume (owner tier) clears
    assert fake.resume(Origin.MESSAGE_OTHER) is False and fake.halted
    assert fake.resume(OWNER) is True and not fake.halted


@pytest.mark.asyncio
async def test_run_ticks_on_the_clock_and_docks_from_the_battery_event() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    em = FakeEmergency()
    rx, active = make_reflexes(fake, clock, sink, emergency=em, tick_s=0.25)
    task = asyncio.get_running_loop().create_task(rx.run())
    try:
        for _ in range(3):
            await asyncio.sleep(0)
        rx.on_battery(batt(20.0))
        for _ in range(10):
            await asyncio.sleep(0)
        assert "dock" in fake.names()
        assert rx.floor.attempts == 1
        em.fire_count = 1
        clock.advance(0.25)
        for _ in range(10):
            await asyncio.sleep(0)
        assert fake.halted  # the tick saw the burst
        active[0] = True
        fake.telemetry_age_s = 5.0
        fake._latch.clear(OWNER)  # pyright: ignore[reportPrivateUsage]
        clock.advance(0.25)
        for _ in range(10):
            await asyncio.sleep(0)
        assert fake.halted and fake.names().count("stop") >= 2  # stale telemetry stopped it again
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# ---- Reflexes over the real BridgeBodyPort ----------


class RealClientDouble:
    """The slice of the link client the port reads (shapes as the real client keeps them)."""

    def __init__(self) -> None:
        self.state = ClientState.CONNECTED
        self.lease_id: int | None = 7
        self.release = asyncio.Event()
        self.drives = 0
        self.stops = 0
        self.docks = 0

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        self.drives += 1
        await self.release.wait()

    async def stop(self) -> bool:
        self.stops += 1
        return True

    async def dock(self) -> dict[str, Any]:
        self.docks += 1
        return {}

    def battery(self) -> dict[str, Any] | None:
        return {"percent": 80, "charging": 0}

    def dock_state(self) -> dict[str, Any]:
        return {"state": 2, "routine": None}


def make_real(clock: ManualClock) -> tuple[BridgeBodyPort, RealClientDouble]:
    client = RealClientDouble()
    port = BridgeBodyPort(client, CFG, clock=clock, log=CommandLog(None, clock))
    port.set_session(SessionState.ENGAGED, "s1")
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.note_telemetry()
    port.note_battery()
    assert port.resume(OWNER)
    return port, client


@pytest.mark.asyncio
async def test_stale_telemetry_during_a_real_burst_stops_it_with_the_real_port() -> None:
    clock = ManualClock(T0)
    port, client = make_real(clock)
    wd = make_wd(clock, [])
    wp = WatchedPort(port, wd)
    rx = Reflexes(
        port,
        CFG,
        clock=clock,
        publish=Sink(),
        motion_active=lambda: wp.motion_active,
    )
    drive = asyncio.get_running_loop().create_task(
        wp.drive(0.2, 0.0, 1.0, origin=OWNER, task_id="t1")
    )
    for _ in range(10):
        await asyncio.sleep(0)
    assert client.drives == 1 and wp.motion_active
    clock.advance(2.9)
    assert await rx.check_telemetry() is False
    rx.on_telemetry()  # a fresh frame arrives: the age restarts
    clock.advance(2.9)
    assert await rx.check_telemetry() is False
    clock.advance(0.2)  # 3.1 s without telemetry
    assert await rx.check_telemetry() is True
    res = await drive
    assert res.ok is False and res.reason == "stopped"
    assert port.halted and client.stops == 1 and not wd.motion


@pytest.mark.asyncio
async def test_battery_floor_dock_through_the_real_port_and_the_hard_floor_refusal() -> None:
    clock = ManualClock(T0)
    port, client = make_real(clock)
    sink = Sink()
    rx = Reflexes(port, CFG, clock=clock, publish=sink, motion_active=lambda: False)
    client.battery = lambda: {"percent": 8, "charging": 0}  # type: ignore[method-assign]
    rx.on_battery({"percent": 8, "charging": 0})
    assert sink.kinds() == ["battery_low", "battery_critical", "battery_dock"]
    # below hard_pct the governor refuses a drive but not the dock the reflex asks for
    drive = await port.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="d")
    assert drive.ok is False and gr.BATTERY_HARD in drive.decision.reasons  # type: ignore[union-attr]
    res = await rx.do_dock()
    assert res is not None and res.ok is True and client.docks == 1
    assert rx.floor.attempts == 1


@pytest.mark.asyncio
async def test_a_stop_latch_blocks_the_reflex_dock_and_it_stays_unrefused_attempts_zero() -> None:
    clock = ManualClock(T0)
    port, client = make_real(clock)
    rx = Reflexes(port, CFG, clock=clock, publish=Sink(), motion_active=lambda: False)
    client.battery = lambda: {"percent": 20, "charging": 0}  # type: ignore[method-assign]
    rx.on_battery({"percent": 20, "charging": 0})
    await port.stop("owner stop", origin=OWNER)
    res = await rx.do_dock()
    assert res is not None and res.ok is False and res.reason == gr.HALTED
    assert client.docks == 0 and rx.floor.attempts == 0 and port.halted


# ---- FakeBodyPort ----------


def test_fake_has_the_bodyport_surface_and_the_same_signatures() -> None:
    port: BodyPort = FakeBodyPort()  # pyright checks the Protocol
    for name in ("drive", "stop", "dock", "undock", "look", "turn_toward", "express", "state"):
        want = inspect.signature(getattr(BodyPort, name))
        got = inspect.signature(getattr(port, name))
        assert [(p.name, p.kind) for p in got.parameters.values()] == [
            (p.name, p.kind) for p in list(want.parameters.values())[1:]
        ], name
        assert inspect.iscoroutinefunction(getattr(BodyPort, name)) is inspect.iscoroutinefunction(
            getattr(port, name)
        ), name


@pytest.mark.asyncio
async def test_fake_stop_is_never_refused_latches_and_ends_a_held_motion() -> None:
    fake = FakeBodyPort(hold=True)
    task = asyncio.get_running_loop().create_task(
        fake.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="d")
    )
    for _ in range(5):
        await asyncio.sleep(0)
    assert fake.motion_active
    for origin in Origin:
        assert await fake.stop("x", origin=origin) is True
    res = await task
    assert res.ok is False and res.reason == "stopped" and fake.halted
    assert not fake.motion_active
    drive = await fake.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="e")
    assert drive.ok is False and drive.reason == gr.HALTED


@pytest.mark.asyncio
async def test_fake_stop_result_false_still_latches() -> None:
    fake = FakeBodyPort(stop_result=False)
    assert await fake.stop("x") is False
    assert fake.halted


@pytest.mark.asyncio
async def test_fake_one_motion_at_a_time_and_release_ends_it_normally() -> None:
    fake = FakeBodyPort(hold=True)
    loop = asyncio.get_running_loop()
    first = loop.create_task(fake.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="a"))
    for _ in range(5):
        await asyncio.sleep(0)
    second = await fake.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="b")
    assert second.ok is False and second.reason == "burst_active"
    fake.release()
    assert (await first).ok is True


@pytest.mark.asyncio
async def test_fake_look_and_express_and_resume() -> None:
    fake = FakeBodyPort()
    snap = await fake.look(origin=OWNER, task_id="l")
    assert snap is fake.snapshot
    fake.link_up = False
    with pytest.raises(Exception, match="link_down"):
        await fake.look(origin=OWNER, task_id="l")
    assert (await fake.express("wave")).ok is False
    await fake.stop("x")
    assert fake.resume(Origin.HEARD_AMBIENT) is False and fake.halted
    assert fake.resume(Origin.SYSTEM) is False and fake.halted
    assert fake.resume(Origin.SYSTEM, console=True) is True and not fake.halted


@pytest.mark.asyncio
async def test_fake_state_reports_what_the_governor_sees() -> None:
    fake = FakeBodyPort(battery_pct=5.0, telemetry_age_s=9.0)
    fake.vetoes["example_veto"] = True
    st = fake.state()
    assert st.battery_pct == 5.0 and st.vetoes == ("example_veto",)
    assert gr.BATTERY_HARD in st.no_motion_reasons and gr.TELEMETRY_STALE in st.no_motion_reasons
    assert gr.VETO_PREFIX + "example_veto" in st.no_motion_reasons


def _real_case(
    case: str, port: BridgeBodyPort, client: RealClientDouble, clock: ManualClock
) -> None:
    if case == "halted":
        port._latch.trip("t")  # pyright: ignore[reportPrivateUsage]
    elif case == "hard_battery":
        client.battery = lambda: {"percent": 5, "charging": 0}  # type: ignore[method-assign]
        port.note_battery()
    elif case == "stale_telemetry":
        clock.advance(3.5)
        port.note_battery()
    elif case == "preempted":
        port.set_preempted(True)
    elif case == "veto":
        port.add_veto("example_veto", lambda: True)
    elif case == "no_lease":
        client.lease_id = None
    elif case == "link_down":
        client.state = ClientState.DISCONNECTED


def _fake_case(case: str, fake: FakeBodyPort) -> None:
    if case == "halted":
        fake._latch.trip("t")  # pyright: ignore[reportPrivateUsage]
    elif case == "hard_battery":
        fake.battery_pct = 5.0
    elif case == "stale_telemetry":
        fake.telemetry_age_s = 3.5
    elif case == "preempted":
        fake.preempted = True
    elif case == "veto":
        fake.vetoes["example_veto"] = True
    elif case == "no_lease":
        fake.lease_held = False
    elif case == "link_down":
        fake.link_up = False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "ready",
        "halted",
        "hard_battery",
        "stale_telemetry",
        "preempted",
        "veto",
        "no_lease",
        "link_down",
    ],
)
async def test_fake_refuses_for_the_same_reasons_as_the_real_port(case: str) -> None:
    clock = ManualClock(T0)
    port, client = make_real(clock)
    fake = FakeBodyPort(limits=limits_from_config(CFG))
    _real_case(case, port, client, clock)
    _fake_case(case, fake)
    real = await port.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="p")
    mine = await fake.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="p")
    assert real.decision is not None and mine.decision is not None
    assert mine.decision.allowed is real.decision.allowed
    assert mine.decision.reasons == real.decision.reasons
    assert mine.reason == real.reason
    # the over-cap and bad-burst refusals come from the same rules
    for ly, dur in ((0.9, 0.5), (0.2, 99.0), (math.nan, 0.5)):
        a = await port.drive(ly, 0.0, dur, origin=OWNER, task_id="q")
        b = await fake.drive(ly, 0.0, dur, origin=OWNER, task_id="q")
        assert a.decision is not None and b.decision is not None
        assert a.decision.reasons == b.decision.reasons


# ---- one dock attempt lasts until docked or dock_timeout_s (BATTERY every 10 s) ----


def run_cadence(f: BatteryFloor, until_s: float, docked_at: float | None = None) -> list[float]:
    """Feed a BATTERY event every 10 s; the ACK returns at once and the robot drives on."""
    docks: list[float] = []
    now = 0.0
    while now <= until_s:
        docked = docked_at is not None and now >= docked_at
        for a in f.update(20.0, False, docked, now):
            if a.kind == FLOOR_DOCK:
                docks.append(now)
                f.dock_done(refused=False, now_s=now)
        now += 10.0
    return docks


def test_f3_no_second_dock_command_while_the_first_routine_runs() -> None:
    f = floor()
    assert run_cadence(f, 119.0) == [0.0]  # a 70 s route: nothing is re-sent mid-route
    assert f.attempts == 1 and not f.needs_human


def test_f3_a_dock_that_never_arrives_retries_after_the_full_window() -> None:
    f = floor()
    assert run_cadence(f, 125.0) == [0.0, 120.0]


def test_f3_docked_state_ends_the_attempt_and_no_more_docks() -> None:
    f = floor()
    assert run_cadence(f, 600.0, docked_at=70.0) == [0.0]
    assert not f.needs_human


def test_f3_needs_human_only_after_dock_retries_full_attempts() -> None:
    f = floor()
    kinds: list[tuple[float, str]] = []
    now = 0.0
    while now <= 500.0:
        for a in f.update(20.0, False, False, now):
            kinds.append((now, a.kind))
            if a.kind == FLOOR_DOCK:
                f.dock_done(refused=False, now_s=now)
        now += 10.0
    docks = [t for t, k in kinds if k == FLOOR_DOCK]
    assert docks == [0.0, 120.0, 240.0]
    need = [t for t, k in kinds if k == FLOOR_NEEDS_HUMAN]
    assert need == [360.0]  # the third attempt ran its full 120 s first


@pytest.mark.asyncio
async def test_f3_reflexes_over_the_fake_dock_is_sent_once_per_window() -> None:
    """The fake dock returns at the ACK and leaves `docked` False, like the bridge ACK."""
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort()
    rx, _ = make_reflexes(fake, clock, sink)
    for step in range(15):  # 0 .. 140 s at the 10 s BATTERY cadence
        before = sink.kinds().count("battery_dock")
        rx.on_battery(batt(20.0))
        if sink.kinds().count("battery_dock") > before:
            await rx.do_dock()
        clock.advance(10.0)
        if step == 7:
            assert fake.names().count("dock") == 1
    assert fake.names().count("dock") == 2  # t=0 and t=120, never in between
    assert "needs_human" not in sink.kinds()


# ---- low: a halted latch with a low battery escalates instead of waiting for ever ----


def test_halted_dock_refusals_escalate_once_then_stay_quiet_and_rearm_on_resume() -> None:
    f = floor()
    out: list[FloorAction] = []
    now = 0.0
    for _ in range(10):
        for a in f.update(20.0, False, False, now, halted=True):
            out.append(a)
            if a.kind == FLOOR_DOCK:
                out.extend(f.dock_done(refused=True, now_s=now, halted=True))
        now += 61.0
    kinds = [a.kind for a in out]
    assert kinds.count(FLOOR_DOCK) == 3  # dock_retries refusals, then no more battery_dock
    assert kinds.count(FLOOR_NEEDS_HUMAN) == 1
    esc = next(a for a in out if a.kind == FLOOR_NEEDS_HUMAN)
    assert esc.halted is True and esc.pct == 20.0
    assert f.attempts == 0 and not f.needs_human
    # the owner resumes: the latch clears, the floor docks again
    assert [a.kind for a in f.update(20.0, False, False, now, halted=False)] == [FLOOR_DOCK]


@pytest.mark.asyncio
async def test_halted_low_battery_reaches_an_announce_through_the_reflexes() -> None:
    clock = ManualClock(T0)
    sink = Sink()
    fake = FakeBodyPort(session=SessionState.HALTED)
    rx, _ = make_reflexes(fake, clock, sink)
    for _ in range(8):
        before = sink.kinds().count("battery_dock")
        rx.on_battery(batt(22.0))
        if sink.kinds().count("battery_dock") > before:
            res = await rx.do_dock()
            assert res is not None and not res.ok
        clock.advance(61.0)
    assert sink.kinds().count("battery_dock") == 3
    assert sink.kinds().count("needs_human") == 1
    ev = next(e for e in sink.events if e.kind == "needs_human")
    assert ev.text_key == "halted_low_battery"
