# Written for this repo (not from the private project).
"""SimLink on its own: setpoints, the deadman, STOP, dock, battery, lease and link state."""

from __future__ import annotations

import asyncio

import pytest

from aibrain.body.link_api import BridgeError, ClientState
from aibrain.core.clock import ManualClock
from aibrain.sim.link import (
    DEADMAN,
    DOCKED,
    DRIVE_END,
    SETPOINT,
    STOP,
    UNDOCKED,
    SimLink,
    SimStopClient,
)

pytestmark = pytest.mark.sim

HZ = 20.0
PERIOD_S = 1.0 / HZ
TTL_MS = 250


async def spin(n: int = 10) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def start_drive(link: SimLink, ly: float = 0.3, rx: float = 0.0) -> asyncio.Task[None]:
    task = asyncio.ensure_future(link.drive(ly, rx, ttl_ms=TTL_MS, hz=HZ))
    await spin()
    return task


async def end(task: asyncio.Task[None]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_a_new_link_is_connected_undocked_and_still() -> None:
    link = SimLink(ManualClock())
    assert link.state is ClientState.CONNECTED and link.lease_id == 1
    assert link.motors == (0.0, 0.0) and not link.moving and link.writes == []
    assert link.battery() == {"percent": 80.0, "charging": 0}
    assert link.dock_state() == {"state": UNDOCKED, "routine": None}


@pytest.mark.asyncio
async def test_drive_holds_the_setpoint_while_it_is_refreshed_and_zeroes_at_its_end() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    task = await start_drive(link, 0.3, -0.1)
    assert link.motors == (0.3, -0.1)
    for _ in range(20):  # one second of refreshes, each well inside the 250 ms ttl
        clock.advance(PERIOD_S)
        await spin()
        assert link.moving
    await end(task)
    assert link.motors == (0.0, 0.0)
    assert [w.cause for w in link.writes] == [SETPOINT, DRIVE_END]  # refreshes are not writes


@pytest.mark.asyncio
async def test_the_deadman_zeroes_the_motors_when_refreshes_stop() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    task = await start_drive(link)
    clock.advance(PERIOD_S)
    await spin()
    last_refresh = clock.monotonic_ns()
    link.stall_refresh = True  # the caller is wedged: no more setpoints, no stop either
    clock.advance(TTL_MS / 1000.0)  # exactly the ttl: still valid
    await spin()
    assert link.moving
    clock.advance(0.001)
    assert not link.moving
    cut = link.writes[-1]
    assert cut.cause == DEADMAN and cut.t_ns == last_refresh + TTL_MS * 1_000_000
    await end(task)
    assert [w.cause for w in link.writes] == [SETPOINT, DEADMAN]  # the wedged drive wrote no end


@pytest.mark.asyncio
async def test_the_deadman_also_covers_a_link_that_went_down() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    task = await start_drive(link)
    link.link_up = False
    assert link.state is ClientState.LOST and link.lease_id is None
    clock.advance(1.0)
    await spin()
    assert not link.moving and link.writes[-1].cause == DEADMAN
    assert await link.stop() is False  # nothing took the STOP: the caller is told
    with pytest.raises(BridgeError, match="link lost"):  # and the drive call does not end "ok"
        await task


@pytest.mark.asyncio
async def test_stop_zeroes_at_once_and_the_drive_in_flight_writes_nothing_more() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    task = await start_drive(link)
    assert await link.stop() is True
    assert not link.moving and link.stops == 1
    for _ in range(5):
        clock.advance(PERIOD_S)
        await spin()
    await end(task)
    assert [w.cause for w in link.writes] == [SETPOINT, STOP]


@pytest.mark.asyncio
async def test_the_stop_client_stops_from_another_thread() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    task = await start_drive(link)
    assert await asyncio.to_thread(SimStopClient(link).stop, 0.02) is True
    assert not link.moving and link.writes[-1].cause == STOP
    await end(task)


@pytest.mark.asyncio
async def test_one_drive_at_a_time_and_bad_parameters_are_refused() -> None:
    link = SimLink(ManualClock())
    task = await start_drive(link)
    with pytest.raises(BridgeError) as ei:
        await link.drive(0.1, 0.0)
    assert ei.value.reason == "drive_busy"
    await end(task)
    for kw in ({"ttl_ms": 0}, {"hz": 0.0}):
        with pytest.raises(ValueError):
            await link.drive(0.1, 0.0, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimLink(ManualClock(), dock_after_s=-1.0)


@pytest.mark.asyncio
async def test_drive_needs_the_link_and_the_lease() -> None:
    link = SimLink(ManualClock())
    link.lease_held = False
    with pytest.raises(BridgeError) as ei:
        await link.drive(0.1, 0.0)
    assert ei.value.reason == "no_lease"
    link.lease_held, link.link_up = True, False
    with pytest.raises(BridgeError):
        await link.drive(0.1, 0.0)
    with pytest.raises(BridgeError):
        await link.dock()
    assert link.writes == []


@pytest.mark.asyncio
async def test_dock_is_acknowledged_at_once_and_reached_later() -> None:
    clock = ManualClock()
    link = SimLink(clock, dock_after_s=3.0)
    assert await link.dock() == {"kind": "ACK"}
    assert link.dock_state() == {"state": UNDOCKED, "routine": "docking"}
    clock.advance(2.9)
    assert link.dock_state()["state"] == UNDOCKED
    clock.advance(0.1)
    assert link.dock_state() == {"state": DOCKED, "routine": None}
    assert link.battery() == {"percent": 80.0, "charging": 1}


@pytest.mark.asyncio
async def test_stop_cancels_a_dock_in_progress_and_driving_leaves_the_dock() -> None:
    clock = ManualClock()
    link = SimLink(clock)
    await link.dock()
    link.stop_now()
    clock.advance(10.0)
    assert link.dock_state() == {"state": UNDOCKED, "routine": None}
    docked = SimLink(clock, docked=True)
    assert docked.dock_state()["state"] == DOCKED
    task = await start_drive(docked)
    assert docked.dock_state()["state"] == UNDOCKED
    await end(task)
    docked.docked = True
    docked.pick_up_off_dock()
    assert docked.battery() == {"percent": 80.0, "charging": 0}
