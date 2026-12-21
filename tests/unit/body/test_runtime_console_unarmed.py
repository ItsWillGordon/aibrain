"""Who moves in RUNTIME mode.

RUNTIME: only an allow-listed owner message or an engaged session moves; a console or development
path needs the arm token. BUILD: everything needs the token. The decision is an explicit switch
over every Origin x Mode x armed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body import port as pt
from aibrain.body.fake import FakeBodyPort
from aibrain.body.governor_rules import CommandKind, Mode, MotionRequest
from aibrain.core.events import Origin, may_act
from tests.unit.body.test_governor_rules import LIM, view
from tests.unit.body.test_port import make

pytestmark = pytest.mark.unit

MOTION = sorted(gr.MOTION_KINDS, key=lambda k: k.value)


def expected(origin: Origin, mode: Mode, armed: bool) -> str | None:
    """The first refusing reason for a plain DRIVE, written out per state (None: allowed)."""
    if not may_act(origin):
        return gr.ORIGIN_NOT_ALLOWED
    if mode is Mode.BUILD:
        return None if armed else gr.BUILD_UNARMED
    if mode is Mode.RUNTIME:
        if armed or origin in (
            Origin.MESSAGE_ALLOWLISTED,
            Origin.OWNER_VERIFIED,
            Origin.HEARD_ADDRESSED,
        ):
            return None
        return gr.CONSOLE_UNARMED  # SYSTEM: console, API, development scripts
    raise AssertionError(mode)


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize("origin", list(Origin))
def test_every_origin_mode_and_arm_state(origin: Origin, mode: Mode, armed: bool) -> None:
    d = gr.decide(
        MotionRequest(CommandKind.DRIVE, origin, ly=0.2, duration_s=0.5),
        view(mode=mode, armed=armed),
        LIM,
    )
    want = expected(origin, mode, armed)
    assert d.allowed is (want is None)
    if want is not None:
        assert d.reason == want and d.reasons[0] == want


@pytest.mark.parametrize("kind", MOTION)
def test_console_motion_in_runtime_needs_the_token_for_every_kind(kind: CommandKind) -> None:
    r = MotionRequest(kind, Origin.SYSTEM, ly=0.2, duration_s=0.5, degrees=30.0)
    d = gr.decide(r, view(mode=Mode.RUNTIME, armed=False), LIM)
    assert not d.allowed and d.reason == gr.CONSOLE_UNARMED
    assert gr.decide(r, view(mode=Mode.RUNTIME, armed=True), LIM).allowed
    # LOOK moves nothing and STOP is never refused
    assert gr.decide(
        MotionRequest(CommandKind.LOOK, Origin.SYSTEM), view(mode=Mode.RUNTIME, armed=False), LIM
    ).allowed
    assert gr.decide(
        MotionRequest(CommandKind.STOP, Origin.SYSTEM), view(mode=Mode.RUNTIME, armed=False), LIM
    ).allowed


@pytest.mark.parametrize("kind", MOTION)
def test_the_battery_floor_reflex_docks_in_runtime_but_nothing_else(kind: CommandKind) -> None:
    r = MotionRequest(kind, Origin.SYSTEM, ly=-0.2, duration_s=0.3, degrees=30.0, reflex=True)
    d = gr.decide(r, view(mode=Mode.RUNTIME, armed=False), LIM)
    assert d.allowed is (kind in (CommandKind.DOCK, CommandKind.DRIVE))  # dock + its nudge
    # BUILD still needs the token for the reflex too
    assert gr.decide(r, view(mode=Mode.BUILD, armed=False), LIM).reason == gr.BUILD_UNARMED


@pytest.mark.asyncio
async def test_port_refuses_a_console_drive_in_runtime_and_lets_the_reflex_dock(
    tmp_path: Path,
) -> None:
    port, client, _log, _clock = make(tmp_path)  # RUNTIME, unarmed, engaged
    res = await port.drive(0.2, 0.0, 0.5, origin=Origin.SYSTEM, task_id="console-1")
    assert not res.ok and res.reason == gr.CONSOLE_UNARMED and client.drives == []
    res2 = await port.undock(origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK)
    assert res2.decision is not None and res2.decision.reason == gr.CONSOLE_UNARMED
    grant = pt.ReflexGrant()
    port.bind_reflex_grant(grant)
    dock = await port.dock(origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK, grant=grant)
    assert dock.decision is not None and dock.decision.allowed
    msg = await port.dock(origin=Origin.MESSAGE_ALLOWLISTED, task_id="msg-1")
    assert msg.decision is not None and gr.CONSOLE_UNARMED not in msg.decision.reasons


@pytest.mark.asyncio
@pytest.mark.parametrize("real", [True, False], ids=["bridge_port", "fake_port"])
async def test_the_reflex_task_id_as_a_string_authorises_nothing(
    tmp_path: Path, real: bool
) -> None:
    """A console caller that names its task "battery_floor" is refused like any other console
    motion: only the grant object the reflex runner bound is the reflex."""
    client = None
    if real:
        port, client, _log, _clock = make(tmp_path)  # RUNTIME, unarmed, engaged
    else:
        port = FakeBodyPort()
    bound = pt.ReflexGrant()
    port.bind_reflex_grant(bound)
    by_name = await port.dock(origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK)
    assert not by_name.ok and by_name.reason == gr.CONSOLE_UNARMED
    forged = await port.dock(origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK, grant=pt.ReflexGrant())
    assert not forged.ok and forged.reason == gr.CONSOLE_UNARMED
    drive = await port.drive(0.2, 0.0, 0.1, origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK)
    assert not drive.ok and drive.reason == gr.CONSOLE_UNARMED
    if client is not None:
        assert client.drives == [] and client.docks == 0
    # an untrusted origin gains nothing from holding the grant either
    heard = await port.dock(origin=Origin.HEARD_AMBIENT, task_id=gr.REFLEX_TASK, grant=bound)
    assert not heard.ok and heard.reason == gr.ORIGIN_NOT_ALLOWED
    ok = await port.dock(origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK, grant=bound)
    assert ok.decision is not None and ok.decision.allowed


@pytest.mark.parametrize("real", [True, False], ids=["bridge_port", "fake_port"])
def test_a_port_takes_one_reflex_grant_and_only_a_grant(tmp_path: Path, real: bool) -> None:
    port: Any = make(tmp_path)[0] if real else FakeBodyPort()
    first = pt.ReflexGrant()
    port.bind_reflex_grant(first)
    port.bind_reflex_grant(first)  # the same object again is not a swap
    with pytest.raises(ValueError):
        port.bind_reflex_grant(pt.ReflexGrant())
    with pytest.raises(ValueError):
        port.bind_reflex_grant("battery_floor")
