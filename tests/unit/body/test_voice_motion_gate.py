# Assembled for this repo: two tests from the private project plus new ones written here.
"""The voice-motion gate at the motion layer (BodyPort), and its switch.

Every motion request made inside a voice turn is refused at the body port, whatever its origin
(OWNER_VERIFIED included). STOP is never refused. The switch is one module constant that is False
and that nothing else reads or sets. The marker of a voice turn is a ContextVar: it is copied into
asyncio tasks (create_task, ensure_future, TaskGroup, to_thread) but NOT into a raw
threading.Thread or loop.run_in_executor, so a motion request from a task spawned inside a voice
turn is still refused.

Doubles only: the real BridgeBodyPort over test_port's FakeClient, and FakeBodyPort.
"""

from __future__ import annotations

import ast
import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body import port as body_port
from aibrain.body.fake import FakeBodyPort
from aibrain.body.port import in_voice_turn, motion_channel, voice_turn
from aibrain.core.events import Origin
from aibrain.core.state import SessionState
from tests.unit.body.test_port import make

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]

MOTION = ("drive", "turn", "dock", "undock")


def moved(port: FakeBodyPort) -> list[str]:
    return [
        c.name
        for c in port.calls
        if c.name in MOTION and c.decision is not None and c.decision.allowed
    ]


async def ask(port: FakeBodyPort, kind: str, origin: Origin) -> object:
    if kind == "drive":
        return await port.drive(0.3, 0.0, 0.05, origin=origin, task_id="t")
    if kind == "turn":
        return await port.turn_toward(20.0, origin=origin, task_id="t")
    if kind == "dock":
        return await port.dock(origin=origin, task_id="t")
    return await port.undock(origin=origin, task_id="t")


# ---- the switch: one constant, off, nothing else reads or sets it --------------------------


def test_the_switch_is_off() -> None:
    assert body_port.VOICE_MOTION_ENABLED is False


def test_nothing_but_the_gate_in_port_py_mentions_the_switch() -> None:
    """No config key, CLI, env var or other module can turn voice motion on: the name appears
    in exactly one source file, and there it is assigned exactly once, at module level."""
    hits = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "src").rglob("*.py"))
        if "VOICE_MOTION_ENABLED" in path.read_text(encoding="utf-8")
    ]
    assert hits == ["src/aibrain/body/port.py"], hits
    tree = ast.parse((ROOT / "src/aibrain/body/port.py").read_text(encoding="utf-8"))
    stores = [
        n
        for n in ast.walk(tree)
        if (isinstance(n, ast.Name) and n.id == "VOICE_MOTION_ENABLED")
        and isinstance(n.ctx, (ast.Store, ast.Del))
    ]
    assert len(stores) == 1
    ops = ROOT / "ops"
    for path in sorted(ops.rglob("*")) if ops.is_dir() else []:
        if path.is_file() and path.suffix in {".toml", ".sh", ".py", ".json", ".env"}:
            assert "VOICE_MOTION" not in path.read_text(encoding="utf-8", errors="ignore")


def test_no_config_field_enables_voice_motion() -> None:
    from aibrain.core.config import BrainConfig

    text = repr(BrainConfig()).lower()
    assert "voice_motion" not in text and "voice_move" not in text


# ---- the fake port (the one every mind-level test runs on) ---------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", list(Origin))
@pytest.mark.parametrize("kind", MOTION)
async def test_fake_port_refuses_every_motion_in_the_voice_channel(
    origin: Origin, kind: str
) -> None:
    port = FakeBodyPort(armed=True, session=SessionState.ENGAGED, docked=(kind == "undock"))
    with voice_turn():
        await ask(port, kind, origin)
    assert moved(port) == [], (kind, origin)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", MOTION)
async def test_control_the_same_request_moves_in_another_channel(kind: str) -> None:
    for channel in (None, "console", "message"):
        port = FakeBodyPort(armed=True, session=SessionState.ENGAGED, docked=(kind == "undock"))
        if channel is None:
            await ask(port, kind, Origin.OWNER_VERIFIED)
        else:
            with motion_channel(channel):
                await ask(port, kind, Origin.OWNER_VERIFIED)
        assert moved(port) == [kind], (kind, channel)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", list(Origin))
async def test_stop_is_never_refused_in_the_voice_channel(origin: Origin) -> None:
    port = FakeBodyPort(armed=True)
    with voice_turn():
        assert await port.stop("test", origin=origin) is True
    assert port.halted


# ---- the real port --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [Origin.OWNER_VERIFIED, Origin.HEARD_ADDRESSED, Origin.SYSTEM])
async def test_real_port_sends_no_frame_for_a_voice_channel_request(
    tmp_path: Path, origin: Origin
) -> None:
    port, client, log, _ = make(tmp_path)
    port.set_calibrated(True)  # so nothing but the voice gate can be the refusal
    port.set_mode(gr.Mode.RUNTIME, armed=True)
    with voice_turn():
        d = await port.drive(0.3, 0.0, 0.05, origin=origin, task_id="t1")
        t = await port.turn_toward(20.0, origin=origin, task_id="t2")
    assert client.drives == [], "a frame reached the bridge client"
    assert not d.ok and d.reason == body_port.VOICE_MOTION_OFF
    assert not t.ok and t.reason == body_port.VOICE_MOTION_OFF
    assert all(r.phase != "start" for r in log.recent()), "an allowed start was logged"


@pytest.mark.asyncio
async def test_real_port_control_moves_outside_the_voice_channel(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    with motion_channel("console"):
        res = await port.drive(0.3, 0.0, 0.05, origin=Origin.OWNER_VERIFIED, task_id="t1")
    assert len(client.drives) == 1, res


@pytest.mark.asyncio
async def test_real_port_stop_is_allowed_in_the_voice_channel(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    with voice_turn():
        assert await port.stop("voice stop", origin=Origin.HEARD_ADDRESSED) is True
    assert client.stops >= 1 and port.state().halted


# ---- resume: a voice turn cannot clear the halted latch ------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", list(Origin))
async def test_a_voice_turn_cannot_resume_either_port(tmp_path: Path, origin: Origin) -> None:
    real, _, _, _ = make(tmp_path)
    fake = FakeBodyPort()
    for port in (real, fake):
        await port.stop("test", origin=Origin.SYSTEM)
        with voice_turn():
            assert port.resume(origin) is False
            assert port.resume(origin, console=True) is False
        assert port.halted
    assert real.resume(Origin.OWNER_VERIFIED) and fake.resume(Origin.OWNER_VERIFIED)


# ---- the marker and background tasks --------------------------------------------------------


@pytest.mark.asyncio
async def test_a_task_spawned_inside_a_voice_turn_is_refused() -> None:
    port = FakeBodyPort(armed=True)

    async def later() -> object:
        assert in_voice_turn() is True
        return await port.dock(origin=Origin.OWNER_VERIFIED, task_id="bg")

    with voice_turn():
        t1 = asyncio.create_task(later())
        t2 = asyncio.ensure_future(later())
        async with asyncio.TaskGroup() as tg:
            t3 = tg.create_task(later())
        res = await asyncio.gather(t1, t2)
    for r in (*res, t3.result()):
        assert not r.ok, r  # type: ignore[attr-defined]
    assert [c for c in port.calls if c.decision is not None and c.decision.allowed] == []


@pytest.mark.asyncio
async def test_asyncio_to_thread_copies_the_marker_but_a_raw_thread_does_not() -> None:
    """Only some hops carry the marker."""
    seen: list[bool] = []
    with voice_turn():
        seen.append(await asyncio.to_thread(in_voice_turn))
        t = threading.Thread(target=lambda: seen.append(in_voice_turn()))
        t.start()
        t.join()
        loop = asyncio.get_running_loop()
        seen.append(await loop.run_in_executor(None, in_voice_turn))
    assert seen[0] is True  # to_thread copies the context
    assert seen[1] is False  # a raw thread starts with an empty one
    assert seen[2] is False  # run_in_executor does not copy either


@pytest.mark.asyncio
async def test_the_marker_does_not_leak_out_of_the_turn() -> None:
    assert in_voice_turn() is False
    with voice_turn():
        assert in_voice_turn() is True
    assert in_voice_turn() is False


@pytest.mark.asyncio
async def test_known_limit_a_run_in_executor_hop_loses_the_marker_and_is_not_gated() -> None:
    """The limit, stated as a test: a request that leaves the turn's context through
    run_in_executor and comes back to the loop is not seen as a voice turn's. The other rules
    (origin, halt latch, caps) still judge it."""
    port = FakeBodyPort()
    loop = asyncio.get_running_loop()

    def hop() -> Any:
        fut = asyncio.run_coroutine_threadsafe(
            port.drive(0.2, 0.0, 0.1, origin=Origin.OWNER_VERIFIED, task_id="hop-1"), loop
        )
        return fut.result(5.0)

    with voice_turn():
        direct = await port.drive(0.2, 0.0, 0.1, origin=Origin.OWNER_VERIFIED, task_id="direct")
        hopped = await loop.run_in_executor(None, hop)
        ambient = await loop.run_in_executor(
            None,
            lambda: asyncio.run_coroutine_threadsafe(
                port.drive(0.2, 0.0, 0.1, origin=Origin.HEARD_AMBIENT, task_id="hop-2"), loop
            ).result(5.0),
        )
    assert not direct.ok and direct.reason == body_port.VOICE_MOTION_OFF  # the gate, where it holds
    assert hopped.ok  # the limit: the hop was not gated
    assert not ambient.ok and ambient.reason == gr.ORIGIN_NOT_ALLOWED  # taint still applies


def test_no_published_module_hops_threads_on_a_motion_path() -> None:
    """run_in_executor is used nowhere in the package, and raw threads exist only in the two
    modules whose threads can do nothing but STOP (the emergency stop and the watchdog)."""
    src = Path(__file__).resolve().parents[3] / "src" / "aibrain"
    raw_thread, executor = [], []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(src).as_posix()
        if rel == "body/port.py":  # mentions the names in the comment that states the limit
            continue
        text = path.read_text(encoding="utf-8")
        if "threading.Thread(" in text:
            raw_thread.append(rel)
        if "run_in_executor" in text:
            executor.append(rel)
    assert executor == []
    assert raw_thread == ["body/emergency.py", "body/reflexes.py"]
