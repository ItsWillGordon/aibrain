"""BodyPort origin vetoes and the motion channel.

Registry rules, the ContextVar channel, the running-motion watcher's lifetime, LOOK and the dock
latch clear. The stop_capable behaviour itself is pinned in tests/unit/safety.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from aibrain.body.port import (
    BodySkills,
    Snapshot,
    current_motion_channel,
    motion_channel,
)
from aibrain.core.bus import spawn
from aibrain.core.events import Origin
from tests.unit.body.test_port import make

pytestmark = pytest.mark.unit

WATCH = "body.origin_veto_watch"


def watchers() -> list[asyncio.Task[Any]]:
    return [t for t in asyncio.all_tasks() if t.get_name() == WATCH and not t.done()]


async def spin(n: int = 30) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


def test_origin_veto_names_share_the_plain_veto_name_space(tmp_path: Path) -> None:
    port, _, _, _ = make(tmp_path)
    port.add_origin_veto("stop_capable", lambda o, c: False)
    with pytest.raises(ValueError):
        port.add_origin_veto("stop_capable", lambda o, c: False)
    with pytest.raises(ValueError):
        port.add_veto("stop_capable", lambda: False)
    port.add_veto("example_veto", lambda: False)
    with pytest.raises(ValueError):
        port.add_origin_veto("example_veto", lambda o, c: False)
    for bad in ("", "Floor", "a b", "x" * 33, "1abc", "veto:x"):
        with pytest.raises(ValueError):
            port.add_origin_veto(bad, lambda o, c: False)
    port.remove_origin_veto("stop_capable")
    port.remove_origin_veto("never_added")
    port.add_veto("stop_capable", lambda: False)  # the name is free again


def test_origin_vetoes_on_passes_origin_and_channel_and_fails_closed(tmp_path: Path) -> None:
    port, _, _, _ = make(tmp_path)
    seen: list[tuple[Origin, str | None]] = []

    def record(o: Origin, c: str | None) -> bool:
        seen.append((o, c))
        return c == "voice"

    def boom(o: Origin, c: str | None) -> bool:
        raise RuntimeError("x")

    port.add_origin_veto("a_rec", record)
    assert port.origin_vetoes_on(Origin.HEARD_ADDRESSED, "voice") == ("a_rec",)
    assert port.origin_vetoes_on(Origin.OWNER_VERIFIED, None) == ()
    assert seen == [(Origin.HEARD_ADDRESSED, "voice"), (Origin.OWNER_VERIFIED, None)]
    port.add_origin_veto("b_boom", boom)
    assert port.origin_vetoes_on(Origin.OWNER_VERIFIED, None) == ("b_boom",)
    assert port.active_vetoes() == ()  # the plain veto API is unchanged
    assert port.state().vetoes == ()


def test_motion_channel_sets_and_restores() -> None:
    assert current_motion_channel() is None
    with motion_channel("voice"):
        assert current_motion_channel() == "voice"
        with motion_channel("console"):
            assert current_motion_channel() == "console"
        assert current_motion_channel() == "voice"
    assert current_motion_channel() is None
    for bad in ("", "Voice", "a b", "x" * 33):
        with pytest.raises(ValueError):
            with motion_channel(bad):
                pass
    assert current_motion_channel() is None


@pytest.mark.asyncio
async def test_motion_channel_crosses_awaits_and_tasks_spawned_inside() -> None:
    got: list[str | None] = []

    async def read() -> str | None:
        await asyncio.sleep(0)
        return current_motion_channel()

    with motion_channel("voice"):
        got.append(await read())
        task = spawn("test.read", read())
        async with asyncio.TaskGroup() as tg:
            tg_task = tg.create_task(read())
    got.extend([await task, tg_task.result()])
    late = spawn("test.read_late", read())  # created outside the block
    got.append(await late)
    assert got == ["voice", "voice", "voice", None]


@pytest.mark.asyncio
async def test_no_watcher_without_origin_vetoes(tmp_path: Path) -> None:
    port, client, _, clock = make(tmp_path)
    port.add_veto("example_veto", lambda: False)
    with motion_channel("voice"):
        task = asyncio.ensure_future(
            port.drive(0.2, 0.0, 1.5, origin=Origin.HEARD_ADDRESSED, task_id="a")
        )
    await spin()
    assert client.drives and watchers() == [] and clock.pending() == 0
    client.release.set()
    assert (await asyncio.wait_for(task, 2.0)).ok


@pytest.mark.asyncio
async def test_watcher_lives_only_while_the_motion_runs(tmp_path: Path) -> None:
    port, client, _, clock = make(tmp_path)
    port.add_origin_veto("stop_capable", lambda o, c: False)
    task = asyncio.ensure_future(
        port.drive(0.2, 0.0, 1.5, origin=Origin.OWNER_VERIFIED, task_id="a")
    )
    await spin()
    assert len(watchers()) == 1
    clock.advance(0.25)
    await spin()
    assert len(watchers()) == 1 and client.stops == 0
    client.release.set()
    assert (await asyncio.wait_for(task, 2.0)).ok
    await spin()
    assert watchers() == []


@pytest.mark.asyncio
async def test_look_is_not_an_origin_veto_motion(tmp_path: Path) -> None:
    async def look() -> Snapshot:
        return Snapshot(b"jpeg", 1)

    port, _, _, _ = make(tmp_path, skills=BodySkills(look=look))
    port.add_origin_veto("stop_capable", lambda o, c: True)
    with motion_channel("voice"):
        snap = await port.look(origin=Origin.HEARD_ADDRESSED, task_id="l")
    assert snap.jpeg == b"jpeg" and watchers() == []


@pytest.mark.asyncio
async def test_dock_latch_clear_refused_when_the_running_dock_is_vetoed(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    on = [False]
    port.add_origin_veto("stop_capable", lambda o, c: on[0] and c == "voice")
    client.dock_gate.clear()
    with motion_channel("voice"):
        task = asyncio.ensure_future(port.dock(origin=Origin.HEARD_ADDRESSED, task_id="d"))
    await spin()
    assert client.docks == 1
    on[0] = True
    assert port._latch_clear_refusal() == "veto_active"  # pyright: ignore[reportPrivateUsage]
    on[0] = False
    assert port._latch_clear_refusal() != "veto_active"  # pyright: ignore[reportPrivateUsage]
    client.dock_gate.set()
    assert (await asyncio.wait_for(task, 2.0)).ok
