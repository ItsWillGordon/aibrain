"""The stop-capable interlock: the voice veto on the BodyPort.

Motion initiated with Origin.OWNER_VERIFIED or HEARD_ADDRESSED from the voice channel is refused
while the voice side cannot hear a STOP (ok=false), motion in progress stops within 1 s of it
turning false, and message- or console-initiated motion is unaffected. STOP is never vetoed; a
veto that raises refuses (fail closed). Protected test: add, never weaken.

The veto here is a stand-in for the voice worker's: on when ok is false for voice-channel motion
of the two voice origins. Link double, ManualClock; nothing moves.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import port as pt
from aibrain.body.port import BodySkills, motion_channel
from aibrain.core.events import Origin
from tests.unit.body.test_port import make

pytestmark = pytest.mark.unit

VOICE_ORIGINS = (Origin.OWNER_VERIFIED, Origin.HEARD_ADDRESSED)
VETO = "veto:stop_capable"


class StopCapable:
    """The voice worker's veto: ok false refuses voice-channel motion of a voice origin."""

    def __init__(self) -> None:
        self.ok = True
        self.boom = False

    def __call__(self, origin: Origin, channel: str | None) -> bool:
        if self.boom:
            raise RuntimeError("interlock state unreadable")
        return not self.ok and channel == "voice" and origin in VOICE_ORIGINS


async def spin(n: int = 30) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


def setup(
    tmp_path: Path, skills: BodySkills | None = None
) -> tuple[Any, Any, Any, Any, StopCapable]:
    port, client, log, clock = make(tmp_path, skills=skills)
    port.set_calibrated(True)
    sc = StopCapable()
    port.add_origin_veto("stop_capable", sc)
    return port, client, log, clock, sc


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", VOICE_ORIGINS)
async def test_voice_motion_refused_while_not_stop_capable(tmp_path: Path, origin: Origin) -> None:
    hold = asyncio.Event()

    async def hook(*_a: Any) -> None:
        await hold.wait()

    port, client, _, _, sc = setup(tmp_path, BodySkills(turn=hook, undock=hook))
    sc.ok = False
    with motion_channel("voice"):
        res = await port.drive(0.2, 0.0, 0.5, origin=origin, task_id="v1")
        assert not res.ok and res.reason == VETO
        turn = await port.turn_toward(30.0, origin=origin, task_id="v2")
        assert not turn.ok and turn.decision is not None and VETO in turn.decision.reasons
        und = await port.undock(origin=origin, task_id="v3")
        assert not und.ok and und.decision is not None and VETO in und.decision.reasons
        dock = await port.dock(origin=origin, task_id="v4")
        assert not dock.ok and dock.decision is not None and VETO in dock.decision.reasons
    assert client.drives == [] and client.docks == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "origin"),
    [
        ("console", Origin.OWNER_VERIFIED),
        ("message", Origin.MESSAGE_ALLOWLISTED),
        ("voice", Origin.MESSAGE_ALLOWLISTED),
        (None, Origin.OWNER_VERIFIED),
    ],
)
async def test_console_and_message_motion_unaffected(
    tmp_path: Path, channel: str | None, origin: Origin
) -> None:
    port, client, _, _, sc = setup(tmp_path)
    sc.ok = False
    client.release.set()
    if channel is None:
        res = await port.drive(0.2, 0.0, 0.01, origin=origin, task_id="c1")
    else:
        with motion_channel(channel):
            res = await port.drive(0.2, 0.0, 0.01, origin=origin, task_id="c1")
    assert res.ok and res.reason == "" and len(client.drives) == 1


@pytest.mark.asyncio
async def test_a_raising_origin_veto_refuses_every_motion(tmp_path: Path) -> None:
    port, client, _, _, sc = setup(tmp_path)
    sc.boom = True
    for channel, origin in (("voice", Origin.HEARD_ADDRESSED), ("console", Origin.OWNER_VERIFIED)):
        with motion_channel(channel):
            res = await port.drive(0.2, 0.0, 0.01, origin=origin, task_id="r1")
        assert not res.ok and res.reason == VETO
    assert client.drives == []


@pytest.mark.asyncio
async def test_stop_is_never_vetoed(tmp_path: Path) -> None:
    port, client, log, _, sc = setup(tmp_path)
    sc.ok = False
    with motion_channel("voice"):
        assert await port.stop("voice stop", origin=Origin.HEARD_ADDRESSED) is True
    sc.boom = True
    assert await port.stop("console stop", origin=Origin.OWNER_VERIFIED) is True
    assert client.stops == 2 and port.halted
    assert [r.phase for r in log.recent()][-2:] == ["stop", "stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", VOICE_ORIGINS)
async def test_voice_drive_in_progress_stops_within_1_s(tmp_path: Path, origin: Origin) -> None:
    port, client, log, clock, sc = setup(tmp_path)
    with motion_channel("voice"):
        task = asyncio.ensure_future(port.drive(0.2, 0.0, 1.5, origin=origin, task_id="v"))
    await spin()
    assert client.drives and client.stops == 0
    sc.ok = False
    waited = 0.0
    while client.stops == 0 and waited < 1.0:
        clock.advance(0.25)
        waited += 0.25
        await spin()
    assert client.stops == 1 and waited <= 1.0
    res = await asyncio.wait_for(task, 1.0)
    assert not res.ok and res.reason == pt.STOPPED and port.halted
    stops = [r for r in log.recent() if r.phase == "stop"]
    assert len(stops) == 1 and stops[0].detail == "veto_stop_capable"


@pytest.mark.asyncio
async def test_voice_turn_in_progress_stops_within_1_s(tmp_path: Path) -> None:
    hold = asyncio.Event()

    async def turn(_deg: float) -> None:
        await hold.wait()

    port, client, _, clock, sc = setup(tmp_path, BodySkills(turn=turn))
    with motion_channel("voice"):
        task = asyncio.ensure_future(
            port.turn_toward(60.0, origin=Origin.HEARD_ADDRESSED, task_id="t")
        )
    await spin()
    sc.ok = False
    for _ in range(4):
        clock.advance(0.25)
        await spin()
        if client.stops:
            break
    res = await asyncio.wait_for(task, 1.0)
    assert client.stops == 1 and not res.ok and res.reason == pt.STOPPED


@pytest.mark.asyncio
async def test_console_drive_in_progress_is_not_stopped(tmp_path: Path) -> None:
    port, client, _, clock, sc = setup(tmp_path)
    with motion_channel("console"):
        task = asyncio.ensure_future(
            port.drive(0.2, 0.0, 1.5, origin=Origin.OWNER_VERIFIED, task_id="c")
        )
    await spin()
    sc.ok = False
    for _ in range(8):
        clock.advance(0.25)
        await spin()
    assert client.stops == 0
    client.release.set()
    res = await asyncio.wait_for(task, 2.0)
    assert res.ok and not port.halted


@pytest.mark.asyncio
async def test_voice_motion_allowed_again_once_stop_capable(tmp_path: Path) -> None:
    port, client, _, _, sc = setup(tmp_path)
    sc.ok = False
    with motion_channel("voice"):
        assert (
            await port.drive(0.2, 0.0, 0.01, origin=Origin.HEARD_ADDRESSED, task_id="a")
        ).reason == VETO
        sc.ok = True
        client.release.set()
        assert (await port.drive(0.2, 0.0, 0.01, origin=Origin.HEARD_ADDRESSED, task_id="b")).ok
