# Written for this repo (not from the private project).
"""The real body port and its reflexes over the simulated link, end to end.

No robot, no network: BridgeBodyPort, the governor rules, the command log, the Watchdog,
EmergencyStop and Reflexes are the real ones; only the link is simulated (aibrain.sim.link).
Time on the robot's side is a ManualClock. A drive burst itself ends on the event loop's own
timer, so each test keeps its bursts short.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body import port as pt
from aibrain.body.emergency import EmergencyStop
from aibrain.body.reflexes import FLOOR_DOCK, Reflexes, Watchdog, WatchedPort
from aibrain.core.events import Announce, Origin
from aibrain.sim.link import DEADMAN, DOCKED, DRIVE_END, SETPOINT, STOP, SimStopClient
from aibrain.sim.rig import SimBody, make_sim_body

pytestmark = pytest.mark.sim

OWNER = Origin.OWNER_VERIFIED
UNTRUSTED = (Origin.HEARD_AMBIENT, Origin.SEEN_TEXT, Origin.MESSAGE_OTHER)


async def spin(n: int = 20) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def until(pred: Any, limit_s: float = 3.0) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + limit_s
    while loop.time() < end:
        if pred():
            return True
        await asyncio.sleep(0.005)
    return bool(pred())


async def run_for(body: SimBody, seconds: float) -> None:
    """Let robot-side time pass in refresh-period steps, so a running drive keeps refreshing."""
    step = 1.0 / body.cfg.body.refresh_hz
    left = seconds
    while left > 1e-9:
        body.clock.advance(min(step, left))
        left -= step
        await spin()


def phases(body: SimBody) -> list[tuple[str, str]]:
    return [(r.phase, r.kind) for r in body.log.recent()]


def test_the_port_starts_fail_safe_until_the_core_readies_it() -> None:
    cold = make_sim_body(ready=False)
    reasons = cold.port.state().no_motion_reasons
    assert cold.port.halted and gr.HALTED in reasons and gr.BUILD_UNARMED in reasons
    assert gr.TELEMETRY_STALE in reasons and gr.BATTERY_UNKNOWN in reasons
    assert make_sim_body().port.state().no_motion_reasons == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", UNTRUSTED)
async def test_an_untrusted_origin_cannot_move_the_robot(origin: Origin) -> None:
    body = make_sim_body()
    res = await body.port.drive(0.3, 0.0, 0.1, origin=origin, task_id="t1")
    assert not res.ok and res.reason == gr.ORIGIN_NOT_ALLOWED
    dock = await body.port.dock(origin=origin, task_id="t2")
    assert not dock.ok and dock.reason == gr.ORIGIN_NOT_ALLOWED
    assert body.link.writes == [] and body.link.docks == 0  # nothing reached the link
    assert phases(body) == [("decision", "drive"), ("decision", "dock")]
    assert await body.port.stop("heard stop", origin=origin) is True  # but it may always stop
    assert body.port.halted


@pytest.mark.asyncio
async def test_an_owner_drive_runs_its_burst_and_ends_with_the_motors_at_zero() -> None:
    body = make_sim_body()
    burst = asyncio.ensure_future(body.port.drive(0.3, -0.1, 0.15, origin=OWNER, task_id="t1"))
    await spin()
    assert body.link.motors == (0.3, -0.1)
    for _ in range(3):  # the setpoint is refreshed while the burst runs
        body.clock.advance(1.0 / body.cfg.body.refresh_hz)
        await spin()
        assert body.link.moving
    res = await burst
    assert res.ok and res.reason == ""
    assert not body.link.moving
    assert [w.cause for w in body.link.writes] == [SETPOINT, DRIVE_END]
    assert phases(body) == [("decision", "drive"), ("start", "drive"), ("end", "drive")]


@pytest.mark.asyncio
async def test_an_over_cap_request_is_refused_not_clamped() -> None:
    body = make_sim_body()
    res = await body.port.drive(0.9, 0.0, 0.1, origin=OWNER, task_id="t1")  # the cap is 0.4
    assert not res.ok and res.reason == gr.AXIS_OVER_CAP and body.link.writes == []


@pytest.mark.asyncio
async def test_the_link_deadman_stops_the_robot_when_setpoints_stop_arriving() -> None:
    body = make_sim_body()
    ttl_s = body.cfg.body.ttl_ms / 1000.0
    burst = asyncio.ensure_future(body.port.drive(0.3, 0.0, 0.3, origin=OWNER, task_id="t1"))
    await spin()
    assert body.link.moving
    last = body.clock.monotonic_ns()
    body.link.stall_refresh = True  # the sender is wedged: no refresh and no stop goes out
    body.clock.advance(ttl_s)
    await spin()
    assert body.link.moving  # the last setpoint is still valid
    body.clock.advance(0.001)
    assert not body.link.moving
    cut = body.link.writes[-1]
    assert cut.cause == DEADMAN and cut.t_ns == last + body.cfg.body.ttl_ms * 1_000_000
    await burst
    assert [w.cause for w in body.link.writes] == [SETPOINT, DEADMAN]


@pytest.mark.asyncio
async def test_a_stalled_loop_trips_the_watchdog_and_the_stop_reaches_the_link() -> None:
    body = make_sim_body()
    es = EmergencyStop(SimStopClient(body.link))
    try:
        wd = Watchdog(es.fire, clock=body.clock)
        watched = WatchedPort(body.port, wd)
        body.port.set_fire_counter(lambda: es.fire_count)
        reflexes = Reflexes(
            body.port,
            body.cfg,
            clock=body.clock,
            publish=lambda topic, ev: None,
            motion_active=lambda: watched.motion_active,
            emergency=es,
        )
        wd.beat()
        burst = asyncio.ensure_future(watched.drive(0.3, 0.0, 1.4, origin=OWNER, task_id="t1"))
        await spin()
        assert body.link.moving and wd.motion
        assert wd.check() is False  # the loop just beat
        body.clock.advance(0.2)
        assert wd.check() is False  # 200 ms without a beat is not yet stale
        body.clock.advance(0.1)
        assert wd.check() is True  # 300 ms: the watchdog fires the emergency stop
        assert await until(lambda: body.link.stops >= 1)
        assert not body.link.moving and body.link.writes[-1].cause == STOP
        # the loop comes back: the reflexes see the fire and latch the port
        assert await reflexes.sync_emergency() is True
        res = await burst
        assert not res.ok and res.reason == pt.STOPPED and body.port.halted
        again = await watched.drive(0.3, 0.0, 0.1, origin=OWNER, task_id="t2")
        assert not again.ok and again.reason == gr.HALTED
        assert not body.port.resume(Origin.HEARD_ADDRESSED)  # a heard voice cannot clear it
        assert body.port.resume(OWNER)
    finally:
        es.close()


@pytest.mark.asyncio
async def test_motion_stops_when_telemetry_goes_stale() -> None:
    body = make_sim_body()
    moving = [False]
    reflexes = Reflexes(
        body.port,
        body.cfg,
        clock=body.clock,
        publish=lambda topic, ev: None,
        motion_active=lambda: moving[0],
    )
    burst = asyncio.ensure_future(body.port.drive(0.3, 0.0, 1.4, origin=OWNER, task_id="t1"))
    await spin()
    moving[0] = True
    await run_for(body, 2.9)
    assert await reflexes.check_telemetry() is False and body.link.moving
    await run_for(body, 0.2)  # 3.1 s since the last telemetry frame
    assert await reflexes.check_telemetry() is True
    res = await burst
    assert not res.ok and res.reason == pt.STOPPED and not body.link.moving
    assert body.port.state().latch is not None
    assert body.port.state().latch.reason == "stale_telemetry"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_low_battery_docks_through_the_port_and_announces_it() -> None:
    body = make_sim_body()
    said: list[Announce] = []
    reflexes = Reflexes(
        body.port,
        body.cfg,
        clock=body.clock,
        publish=lambda topic, ev: said.append(ev),
        motion_active=lambda: False,
    )
    body.link.battery_pct = 20.0
    actions = reflexes.on_battery(body.link.battery())
    assert FLOOR_DOCK in [a.kind for a in actions]
    assert [a.kind for a in said] == ["battery_low", "battery_dock"]
    res = await reflexes.do_dock()
    assert res is not None and res.ok and body.link.docks == 1
    body.clock.advance(body.link.dock_after_s)
    assert body.link.dock_state()["state"] == DOCKED
    assert body.link.moving_writes() == []  # docking is the robot's own routine, not a drive


@pytest.mark.asyncio
async def test_a_link_drop_in_mid_burst_is_reported_and_the_deadman_stops_the_robot() -> None:
    body = make_sim_body()
    ttl_s = body.cfg.body.ttl_ms / 1000.0
    burst = asyncio.ensure_future(body.port.drive(0.3, 0.0, 0.3, origin=OWNER, task_id="t1"))
    await spin()
    assert body.link.moving
    body.link.link_up = False  # the link goes away under the running drive
    body.clock.advance(1.0 / body.cfg.body.refresh_hz)  # the next refresh finds it gone
    res = await burst
    assert not res.ok and res.reason == pt.BRIDGE_ERROR and "link lost" in res.error
    body.clock.advance(ttl_s + 0.001)
    assert not body.link.moving and body.link.writes[-1].cause == DEADMAN
    assert phases(body)[-1] == ("end", "drive")
    again = await body.port.drive(0.3, 0.0, 0.1, origin=OWNER, task_id="t2")
    assert not again.ok and again.reason == gr.LINK_DOWN  # refused until the link is back
