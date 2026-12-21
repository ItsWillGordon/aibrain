"""BodyPort over a link double: the governor gate, vetoes, STOP, CommandLog.

The double mimics the link client surface the port reads. Battery and dock inputs have the shapes
the real client keeps (``{"percent": n, "charging": 0|1, ...}`` from the BATTERY event; a
``{"state": 0|1|2, "routine": ...}`` dock dict).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body import port as pt
from aibrain.body.command_log import CommandLog
from aibrain.body.link_api import BridgeError, ClientState
from aibrain.body.port import (
    BodyRefused,
    BodySkills,
    BridgeBodyPort,
    Snapshot,
    limits_from_config,
    parse_battery,
)
from aibrain.core.clock import ManualClock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState
from tests.unit.body.wallclock import within

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED


class FakeClient:
    """The slice of the link client the port uses."""

    def __init__(self) -> None:
        self.state = ClientState.CONNECTED
        self.lease_id: int | None = 7
        self.batt: dict[str, Any] | None = {"percent": 80, "charging": 0, "amps": 0.1, "volts": 8.0}
        self.dock_dict: dict[str, Any] = {"state": 2, "routine": None}
        self.drives: list[tuple[float, float, int, float]] = []
        self.stops = 0
        self.docks = 0
        self.drive_error: Exception | None = None
        self.dock_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.release = asyncio.Event()
        self.dock_gate = asyncio.Event()  # set: dock returns at once; clear: it waits for the ACK
        self.dock_gate.set()
        self._running = False

    @property
    def state_(self) -> ClientState:  # pragma: no cover - keeps the property protocol honest
        return self.state

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        if self._running:  # the real client: one drive at a time
            raise BridgeError("drive already running", reason="drive_busy")
        self.drives.append((ly, rx, ttl_ms, hz))
        if self.drive_error is not None:
            raise self.drive_error
        self._running = True
        try:
            await self.release.wait()
        finally:
            self._running = False

    async def stop(self) -> bool:
        self.stops += 1
        if self.stop_error is not None:
            raise self.stop_error
        return True

    async def dock(self) -> dict[str, Any]:
        self.docks += 1
        if self.dock_error is not None:
            raise self.dock_error
        await self.dock_gate.wait()
        return {"kind": "ACK"}

    def battery(self) -> dict[str, Any] | None:
        return dict(self.batt) if self.batt is not None else None

    def dock_state(self) -> dict[str, Any]:
        return dict(self.dock_dict)


def make(
    tmp_path: Path, *, cfg: BrainConfig | None = None, skills: BodySkills | None = None
) -> tuple[BridgeBodyPort, FakeClient, CommandLog, ManualClock]:
    clock = ManualClock(1_000_000_000_000)
    client = FakeClient()
    log = CommandLog(tmp_path / "commands.jsonl", clock)
    port = BridgeBodyPort(client, cfg or BrainConfig(), clock=clock, log=log, skills=skills)
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED, "s1")
    port.note_telemetry()
    port.note_battery()
    assert port.resume(OWNER)
    return port, client, log, clock


def kinds(log: CommandLog) -> list[tuple[str, str]]:
    return [(r.phase, r.kind) for r in log.recent()]


def test_port_starts_halted_unarmed_in_build_mode() -> None:
    clock = ManualClock()
    port = BridgeBodyPort(FakeClient(), BrainConfig(), clock=clock, log=CommandLog(None, clock))
    st = port.state()
    assert st.halted and st.session == "halted"
    assert gr.HALTED in st.no_motion_reasons and gr.BUILD_UNARMED in st.no_motion_reasons


@pytest.mark.asyncio
async def test_drive_runs_the_burst_and_logs_start_and_end(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    res = await port.drive(0.3, -0.1, 0.05, origin=OWNER, task_id="t1")
    assert res.ok and res.decision is not None and res.decision.allowed
    assert client.drives == [(0.3, -0.1, 350, 15.0)]  # ttl and refresh from config
    assert res.elapsed_s >= 0.04
    assert kinds(log) == [("decision", "drive"), ("start", "drive"), ("end", "drive")]
    assert log.recent()[1].expected_duration_s == 0.05 and log.recent()[2].ok is True


@pytest.mark.asyncio
async def test_drive_refuses_over_the_config_cap_not_a_builtin_one(tmp_path: Path) -> None:
    cfg = BrainConfig.model_validate({"body": {"max_axis": 1.0}})
    port, client, log, _ = make(tmp_path, cfg=cfg)
    res = await port.drive(1.0, 5.0, 0.02, origin=OWNER, task_id="t")
    assert not res.ok and res.reason == gr.AXIS_OVER_CAP and client.drives == []
    assert log.recent()[-1].allowed is False and log.recent()[-1].reason == gr.AXIS_OVER_CAP
    res = await port.drive(1.0, -1.0, 0.02, origin=OWNER, task_id="t")
    assert res.ok and client.drives[0][:2] == (1.0, -1.0)
    assert res.decision is not None and gr.NOTE_SLOW_STOP in res.decision.notes
    assert port.axis_cap == 1.0
    cfg2 = BrainConfig.model_validate({"body": {"max_axis": 0.4}})
    port2, client2, _, _ = make(tmp_path, cfg=cfg2)
    assert (await port2.drive(1.0, 0.0, 0.02, origin=OWNER, task_id="t")).reason == (
        gr.AXIS_OVER_CAP
    )
    port2.note_info({"policy_cap": 0.25})  # the bridge's lower cap refuses what 0.4 allowed
    assert (await port2.drive(0.3, 0.0, 0.02, origin=OWNER, task_id="t")).reason == (
        gr.AXIS_OVER_CAP
    )
    assert (await port2.drive(0.25, 0.0, 0.02, origin=OWNER, task_id="t")).ok
    assert client2.drives[0][:2] == (0.25, 0.0)


@pytest.mark.asyncio
async def test_refused_drive_never_reaches_the_bridge(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    port.set_preempted(True)
    res = await port.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="t")
    assert not res.ok and res.reason == gr.PREEMPTED and client.drives == []
    assert kinds(log) == [("decision", "drive")] and log.recent()[0].allowed is False


@pytest.mark.parametrize("origin", [Origin.HEARD_AMBIENT, Origin.SEEN_TEXT, Origin.MESSAGE_OTHER])
@pytest.mark.asyncio
async def test_untrusted_origins_cannot_move_the_body(tmp_path: Path, origin: Origin) -> None:
    port, client, _, _ = make(tmp_path)
    res = await port.drive(0.2, 0.0, 0.5, origin=origin, task_id="t")
    assert res.reason == gr.ORIGIN_NOT_ALLOWED and client.drives == []
    assert (await port.dock(origin=origin, task_id="t")).reason == gr.ORIGIN_NOT_ALLOWED
    assert client.docks == 0


@pytest.mark.asyncio
async def test_telemetry_goes_stale_after_three_seconds(tmp_path: Path) -> None:
    port, client, _, clock = make(tmp_path)
    clock.advance(3.0)
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok
    clock.advance(0.01)
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert res.reason == gr.TELEMETRY_STALE and len(client.drives) == 1
    port.note_telemetry()
    port.note_battery()
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok


@pytest.mark.asyncio
async def test_no_telemetry_yet_is_stale(tmp_path: Path) -> None:
    clock = ManualClock()
    port = BridgeBodyPort(FakeClient(), BrainConfig(), clock=clock, log=CommandLog(None, clock))
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED)
    port.resume(OWNER)
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert res.reason == gr.TELEMETRY_STALE


@pytest.mark.asyncio
async def test_link_down_and_lease_lost_come_from_the_client(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.state = ClientState.LOST
    down = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert down.decision is not None and gr.LINK_DOWN in down.decision.reasons
    client.state = ClientState.CONNECTED
    client.lease_id = None
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).reason == gr.NO_LEASE


@pytest.mark.asyncio
async def test_charging_vetoes_drive_but_undock_is_possible(tmp_path: Path) -> None:
    undocks: list[int] = []

    async def undock() -> None:
        undocks.append(1)

    port, client, _, _ = make(tmp_path, skills=BodySkills(undock=undock))
    client.batt = {"percent": 90, "charging": 1}
    client.dock_dict = {"state": 1, "routine": None}
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).reason == gr.DOCKED_CHARGING
    assert (await port.dock(origin=OWNER, task_id="t")).reason == gr.ALREADY_DOCKED
    assert (await port.undock(origin=OWNER, task_id="t")).ok and undocks == [1]


@pytest.mark.asyncio
async def test_battery_floor_through_the_port(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.batt = {"percent": 9, "charging": 0}
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).reason == gr.BATTERY_HARD
    assert (await port.dock(origin=OWNER, task_id="t")).ok and client.docks == 1
    client.batt = None
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).reason == gr.BATTERY_UNKNOWN


# ---- vetoes ----------


@pytest.mark.asyncio
async def test_a_veto_blocks_motion_and_never_stop(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    port.add_veto("example_veto", lambda: True)
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert res.reason == "veto:example_veto" and client.drives == []
    assert port.state().vetoes == ("example_veto",)
    assert await port.stop("test") is True and client.stops == 1


@pytest.mark.asyncio
async def test_a_veto_that_raises_counts_as_active(tmp_path: Path) -> None:
    port, _, _, _ = make(tmp_path)

    def boom() -> bool:
        raise RuntimeError("probe failed")

    port.add_veto("example_guard", boom)
    assert port.active_vetoes() == ("example_guard",)
    assert not (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok
    port.remove_veto("example_guard")
    assert port.active_vetoes() == ()
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok


def test_veto_registry_validates_names(tmp_path: Path) -> None:
    port, _, _, _ = make(tmp_path)
    port.add_veto("stop_capable", lambda: False)
    with pytest.raises(ValueError):
        port.add_veto("stop_capable", lambda: False)
    for bad in ("", "Floor", "a b", "x" * 33, "1abc", "veto:x"):
        with pytest.raises(ValueError):
            port.add_veto(bad, lambda: False)
    assert port.active_vetoes() == ()


# ---- STOP ----------


@pytest.mark.asyncio
async def test_stop_is_never_gated(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    client.state = ClientState.LOST
    client.lease_id = None
    port.add_veto("example_veto", lambda: True)
    assert await port.stop("owner stop") is True
    assert port.halted and client.stops == 1
    last = log.recent()[-1]
    assert last.phase == "stop" and last.allowed and last.detail == "owner_stop"


@pytest.mark.asyncio
async def test_stop_survives_a_bridge_error_and_a_dead_log(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    client.stop_error = BridgeError("closed")
    log.close()
    assert await port.stop("x") is False
    assert port.halted


@pytest.mark.asyncio
async def test_stop_latches_and_blocks_the_next_drive_until_owner_resume(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    await port.stop("x")
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).reason == gr.HALTED
    assert not port.resume(Origin.HEARD_ADDRESSED)
    assert not port.resume(Origin.SYSTEM)
    assert port.halted
    assert port.resume(Origin.MESSAGE_ALLOWLISTED)
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok
    assert len(client.drives) == 1


@pytest.mark.wallclock
@pytest.mark.asyncio
async def test_stop_ends_a_running_burst_early(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    task = asyncio.ensure_future(port.drive(0.2, 0, 1.5, origin=OWNER, task_id="long"))
    for _ in range(100):
        if client.drives:
            break
        await asyncio.sleep(0.005)
    assert client.drives
    await port.stop("stop now")
    res = await asyncio.wait_for(task, within(1.0))
    assert not res.ok and res.reason == pt.STOPPED and res.elapsed_s < 1.0
    assert log.recent()[-1].phase == "stop" or any(r.phase == "end" for r in log.recent())


@pytest.mark.asyncio
async def test_only_one_burst_at_a_time(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    first = asyncio.ensure_future(port.drive(0.2, 0, 0.3, origin=OWNER, task_id="a"))
    for _ in range(100):
        if client.drives:
            break
        await asyncio.sleep(0.005)
    second = await port.drive(0.2, 0, 0.1, origin=OWNER, task_id="b")
    assert second.reason == pt.BURST_ACTIVE and len(client.drives) == 1
    assert (await port.dock(origin=OWNER, task_id="b")).reason == pt.BURST_ACTIVE
    client.release.set()
    assert (await first).ok


# ---- errors from the bridge ----------


@pytest.mark.asyncio
async def test_bridge_nack_is_reported_with_its_reason(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    client.drive_error = BridgeError("policy_cap", reason="policy_cap")
    res = await port.drive(0.2, 0, 0.1, origin=OWNER, task_id="t")
    assert not res.ok and res.reason == "policy_cap" and res.error == "policy_cap"
    assert log.recent()[-1].phase == "end" and log.recent()[-1].ok is False
    client.drive_error = BridgeError("connection lost")
    assert (await port.drive(0.2, 0, 0.1, origin=OWNER, task_id="t")).reason == pt.BRIDGE_ERROR


@pytest.mark.asyncio
async def test_dock_nack_is_reported(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.dock_error = BridgeError("stop_latched", reason="stop_latched")
    res = await port.dock(origin=OWNER, task_id="t")
    assert not res.ok and res.reason == "stop_latched"


# ---- the log is a precondition of motion ----------


@pytest.mark.asyncio
async def test_motion_that_cannot_be_logged_is_refused(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    log.close()
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert not res.ok and res.reason == pt.COMMAND_LOG_UNWRITABLE and client.drives == []
    assert (await port.dock(origin=OWNER, task_id="t")).reason == pt.COMMAND_LOG_UNWRITABLE


# ---- turn, look, express ----------


@pytest.mark.asyncio
async def test_turn_needs_calibration_then_calls_the_skill(tmp_path: Path) -> None:
    turned: list[float] = []

    async def turn(deg: float) -> None:
        turned.append(deg)

    port, _, _, _ = make(tmp_path, skills=BodySkills(turn=turn))
    assert (await port.turn_toward(45.0, origin=OWNER, task_id="t")).reason == gr.UNCALIBRATED
    port.set_calibrated(True)
    assert (await port.turn_toward(45.0, origin=OWNER, task_id="t")).ok and turned == [45.0]
    assert (await port.turn_toward(float("nan"), origin=OWNER, task_id="t")).reason == gr.NOT_FINITE


@pytest.mark.asyncio
async def test_missing_skills_refuse_after_the_governor(tmp_path: Path) -> None:
    port, _, _, _ = make(tmp_path)
    port.set_calibrated(True)
    assert (await port.turn_toward(10.0, origin=OWNER, task_id="t")).reason == pt.SKILL_UNAVAILABLE
    assert (await port.undock(origin=OWNER, task_id="t")).reason == pt.SKILL_UNAVAILABLE
    with pytest.raises(BodyRefused) as ei:
        await port.look(origin=OWNER, task_id="t")
    assert ei.value.reason == pt.SKILL_UNAVAILABLE


@pytest.mark.asyncio
async def test_look_goes_through_the_governor(tmp_path: Path) -> None:
    async def look() -> Snapshot:
        return Snapshot(jpeg=b"\xff\xd8", ts_ns=1)

    port, client, log, _ = make(tmp_path, skills=BodySkills(look=look))
    assert (await port.look(origin=OWNER, task_id="t")).jpeg == b"\xff\xd8"
    with pytest.raises(BodyRefused) as ei:
        await port.look(origin=Origin.SEEN_TEXT, task_id="t")
    assert ei.value.reason == gr.ORIGIN_NOT_ALLOWED
    client.state = ClientState.LOST
    with pytest.raises(BodyRefused):
        await port.look(origin=OWNER, task_id="t")
    assert ("end", "look") in kinds(log)


@pytest.mark.asyncio
async def test_express_is_a_stub(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    res = await port.express("happy")
    assert not res.ok and res.reason == pt.EXPRESS_UNAVAILABLE and client.drives == []
    assert log.recent()[-1].kind == "express"


# ---- state and parsing ----------


@pytest.mark.asyncio
async def test_state_reports_no_motion_reasons(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    st = port.state()
    assert st.no_motion_reasons == () and st.battery_pct == 80.0 and st.charging is False
    assert st.docked is False and st.link_up and st.lease_held and not st.halted
    assert st.session == "engaged" and st.telemetry_age_s == 0.0
    client.state = ClientState.LOST
    port.set_config_valid(False)
    assert {gr.LINK_DOWN, gr.INVALID_CONFIG} <= set(port.state().no_motion_reasons)


@pytest.mark.asyncio
async def test_invalid_config_refuses_motion(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    port.set_config_valid(False)
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert res.reason == gr.INVALID_CONFIG and client.drives == []


@pytest.mark.parametrize("session", list(SessionState))
@pytest.mark.asyncio
async def test_every_session_state_through_the_port(tmp_path: Path, session: SessionState) -> None:
    port, client, _, _ = make(tmp_path)
    port.set_session(session)
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")
    assert res.ok is (session is SessionState.ENGAGED)  # DOCKING refuses a drive
    assert bool(client.drives) is res.ok


def test_note_info_takes_battery_dock_and_policy_cap(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.batt = None
    port.note_info(
        {"battery": {"charging": 0, "percent": 55}, "dock": {"state": 2}, "policy_cap": 0.5}
    )
    st = port.state()
    assert st.battery_pct == 55.0 and st.docked is False
    assert port.axis_cap == 0.4  # config 0.4 is lower than the bridge's 0.5: the lower wins
    port.note_info({"policy_cap": 0.25})
    assert port.axis_cap == 0.25
    port.note_info({"policy_cap": 0.0})  # unusable: no motion
    assert gr.INVALID_CONFIG in port.state().no_motion_reasons


def test_limits_from_config_reads_config_only() -> None:
    cfg = BrainConfig.model_validate(
        {
            "body": {"max_axis": 1.0, "max_burst_s": 2.0},
            "battery": {"warn_pct": 40, "dock_pct": 20, "hard_pct": 5},
        }
    )
    lim = limits_from_config(cfg)
    assert (lim.axis_cap, lim.max_burst_s, lim.warn_pct, lim.dock_pct, lim.hard_pct) == (
        1.0,
        2.0,
        40,
        20,
        5,
    )
    assert limits_from_config(cfg, 0.6).axis_cap == 0.6


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, (None, None)),
        ({"percent": 80, "charging": 1}, (80.0, True)),
        ({"percent": 0, "charging": 0}, (0.0, False)),
        ({"percent": None, "charging": None}, (None, None)),  # INFO before the first BATTERY event
        ({"percent": 101}, (None, None)),
        ({"percent": -1, "charging": 2}, (None, None)),
        ({"percent": True, "charging": "yes"}, (None, None)),
        ({"percent": float("nan")}, (None, None)),
        ({}, (None, None)),
    ],
)
def test_parse_battery(
    raw: dict[str, Any] | None, expected: tuple[float | None, bool | None]
) -> None:
    assert parse_battery(raw) == expected


# ---- STOP first, nothing delays or raises it ----------


async def until(pred: Callable[[], object]) -> None:
    for _ in range(300):
        if pred():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never held")


async def start_burst(port: BridgeBodyPort, client: FakeClient, secs: float = 1.0) -> Any:
    task = asyncio.ensure_future(port.drive(0.2, 0, secs, origin=OWNER, task_id="burst"))
    await until(lambda: client.drives)
    return task


@pytest.mark.asyncio
async def test_two_stops_in_one_loop_turn_both_reach_the_client(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    burst = await start_burst(port, client)
    assert await port.stop("a") is True
    second = asyncio.ensure_future(port.stop("b"))  # a second STOP source, same loop turn
    res = await asyncio.gather(second, return_exceptions=True)
    assert res == [True] and client.stops == 2
    assert (await burst).reason == pt.STOPPED


@pytest.mark.asyncio
async def test_stop_at_the_burst_deadline_is_sent_and_does_not_raise(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    burst = await start_burst(port, client)
    cm = port._burst_cm
    assert cm is not None
    cm.reschedule(asyncio.get_running_loop().time())  # the deadline fires on the next iteration
    stop = asyncio.ensure_future(port.stop("deadline"))  # runs while the Timeout is EXPIRING
    res = await asyncio.gather(stop, return_exceptions=True)
    assert res == [True] and client.stops == 1
    assert (await burst).reason == pt.STOPPED  # an explicit STOP is reported as one


@pytest.mark.asyncio
async def test_stop_is_sent_even_when_every_bookkeeping_step_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port, client, log, _ = make(tmp_path)
    burst = await start_burst(port, client)

    def boom(**_kw: object) -> None:
        raise RuntimeError("disk")

    monkeypatch.setattr(log, "append", boom)
    assert await port.stop("x") is True and client.stops == 1 and port.halted
    assert (await burst).reason == pt.STOPPED


@pytest.mark.asyncio
async def test_stop_while_a_veto_raises(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)

    def boom() -> bool:
        raise RuntimeError("probe failed")

    port.add_veto("example_guard", boom)
    assert await port.stop("x") is True and client.stops == 1


@pytest.mark.asyncio
async def test_stop_goes_to_the_client_before_the_burst_is_touched(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    burst = await start_burst(port, client)
    cm = port._burst_cm
    assert cm is not None
    loop = asyncio.get_running_loop()
    seen: list[tuple[bool, bool]] = []
    real_stop = client.stop

    async def stop_first() -> bool:
        # at the moment the stop goes out: burst deadline untouched, nothing logged yet
        seen.append(
            (
                (cm.when() or 0.0) - loop.time() > 0.5,
                not any(r.phase == "stop" for r in log.recent()),
            )
        )
        return await real_stop()

    client.stop = stop_first  # type: ignore[method-assign]
    await port.stop("x")
    assert seen == [(True, True)]
    await burst


@pytest.mark.asyncio
async def test_stop_records_the_requesting_origin(tmp_path: Path) -> None:
    port, _, log, _ = make(tmp_path)
    await port.stop("ambient")
    assert log.recent()[-1].origin == Origin.SYSTEM.value
    await port.stop("owner says stop", origin=OWNER)
    last = log.recent()[-1]
    assert last.phase == "stop" and last.origin == OWNER.value


# ---- STOP ends every kind of motion; one motion at a time ----------


@pytest.mark.asyncio
async def test_stop_cancels_a_running_turn_and_no_frame_follows(tmp_path: Path) -> None:
    holder: dict[str, Any] = {"cancelled": False}

    async def turn(_deg: float) -> None:
        client = holder["client"]
        try:
            while True:  # turn chunks: each one calls drive, whose opening frame clears the latch
                await client.drive(0.2, 0.0)
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            holder["cancelled"] = True
            raise

    port, client, _, _ = make(tmp_path, skills=BodySkills(turn=turn))
    holder["client"] = client
    client.release.set()
    port.set_calibrated(True)
    task = asyncio.ensure_future(port.turn_toward(90.0, origin=OWNER, task_id="turn"))
    await until(lambda: len(client.drives) >= 2)
    await port.stop("stop turn")
    res = await asyncio.wait_for(task, 1.0)
    assert not res.ok and res.reason == pt.STOPPED and holder["cancelled"]
    n = len(client.drives)
    await asyncio.sleep(0.05)
    assert len(client.drives) == n  # nothing drove after the STOP
    assert port.halted and not port.resume(Origin.SYSTEM)
    again = await port.turn_toward(10.0, origin=OWNER, task_id="turn2")
    assert again.reason == gr.HALTED


@pytest.mark.asyncio
async def test_stop_cancels_a_running_undock(tmp_path: Path) -> None:
    holder: dict[str, Any] = {"cancelled": False}

    async def undock() -> None:
        try:
            while True:
                await holder["client"].drive(-0.2, 0.0)
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            holder["cancelled"] = True
            raise

    port, client, _, _ = make(tmp_path, skills=BodySkills(undock=undock))
    holder["client"] = client
    client.release.set()
    task = asyncio.ensure_future(port.undock(origin=OWNER, task_id="u"))
    await until(lambda: len(client.drives) >= 2)
    await port.stop("stop undock")
    res = await asyncio.wait_for(task, 1.0)
    assert not res.ok and res.reason == pt.STOPPED and holder["cancelled"]
    n = len(client.drives)
    await asyncio.sleep(0.05)
    assert len(client.drives) == n


@pytest.mark.asyncio
async def test_stop_cancels_a_dock_waiting_for_its_ack(tmp_path: Path) -> None:
    port, client, log, _ = make(tmp_path)
    client.dock_gate.clear()
    task = asyncio.ensure_future(port.dock(origin=OWNER, task_id="d"))
    await until(lambda: client.docks == 1)
    await port.stop("stop dock")
    res = await asyncio.wait_for(task, 1.0)
    assert not res.ok and res.reason == pt.STOPPED
    ends = [r for r in log.recent() if r.phase == "end" and r.kind == "dock"]
    assert len(ends) == 1 and ends[0].ok is False


@pytest.mark.parametrize("second", ["drive", "dock", "undock", "turn"])
@pytest.mark.parametrize("first", ["drive", "dock", "undock", "turn"])
@pytest.mark.asyncio
async def test_one_motion_at_a_time_for_every_kind(tmp_path: Path, first: str, second: str) -> None:
    hold = asyncio.Event()
    started: list[str] = []

    async def turn(_deg: float) -> None:
        started.append("turn")
        await hold.wait()

    async def undock() -> None:
        started.append("undock")
        await hold.wait()

    port, client, log, _ = make(tmp_path, skills=BodySkills(turn=turn, undock=undock))
    port.set_calibrated(True)

    def request(kind: str) -> Any:
        if kind == "drive":
            return port.drive(0.2, 0, 0.5, origin=OWNER, task_id=kind)
        if kind == "dock":
            return port.dock(origin=OWNER, task_id=kind)
        if kind == "undock":
            return port.undock(origin=OWNER, task_id=kind)
        return port.turn_toward(20.0, origin=OWNER, task_id=kind)

    if first == "dock":
        client.dock_gate.clear()
    task = asyncio.ensure_future(request(first))
    await until(lambda: client.drives or client.docks or started)
    res = await request(second)
    assert res.reason == pt.BURST_ACTIVE
    starts = [r for r in log.recent() if r.kind == second and r.phase == "start"]
    assert len(starts) == (1 if first == second else 0)  # the refused one never started
    hold.set()
    client.dock_gate.set()
    client.release.set()
    assert (await asyncio.wait_for(task, 1.0)).ok
    assert (await request("drive")).ok  # the flag is cleared when the motion ends


@pytest.mark.asyncio
async def test_a_failing_motion_clears_the_busy_flag(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.dock_error = BridgeError("stop_latched", reason="stop_latched")
    assert (await port.dock(origin=OWNER, task_id="d")).reason == "stop_latched"
    client.release.set()
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t")).ok
    port.set_calibrated(True)
    assert (await port.turn_toward(10.0, origin=OWNER, task_id="x")).reason == pt.SKILL_UNAVAILABLE
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="t2")).ok


# ---- the battery reading has an age ----------


@pytest.mark.asyncio
async def test_the_battery_reading_goes_stale_after_its_own_window(tmp_path: Path) -> None:
    port, client, _, clock = make(tmp_path)
    client.release.set()
    clock.advance(35.0)
    port.note_telemetry()
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="a")).ok  # age 35.0: still fresh
    clock.advance(0.01)
    port.note_telemetry()
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="b")
    assert res.reason == gr.BATTERY_UNKNOWN and len(client.drives) == 1
    assert port.state().battery_pct is None
    assert (await port.dock(origin=OWNER, task_id="c")).ok  # docking stays possible
    port.note_battery()  # a fresh BATTERY event
    assert port.state().battery_pct == 80.0
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="d")).ok


@pytest.mark.asyncio
async def test_info_battery_stale_makes_the_battery_unknown(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.release.set()
    port.note_info({"battery": {"charging": 0, "percent": 55}, "battery_stale": True})
    assert port.state().battery_pct is None
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="a")
    assert res.reason == gr.BATTERY_UNKNOWN
    port.note_info({"battery": {"charging": 0, "percent": 55}, "battery_stale": False})
    assert port.state().battery_pct == 80.0  # the client's fresh reading wins over INFO
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="b")).ok
    port.note_info({"battery_stale": True})
    assert port.state().battery_pct is None
    port.note_battery()
    assert port.state().battery_pct == 80.0


@pytest.mark.asyncio
async def test_an_info_battery_ages_out_too(tmp_path: Path) -> None:
    port, client, _, clock = make(tmp_path)
    client.batt = None
    port.note_info({"battery": {"charging": 0, "percent": 55}, "battery_stale": False})
    assert port.state().battery_pct == 55.0
    clock.advance(35.01)
    assert port.state().battery_pct is None
    assert gr.BATTERY_UNKNOWN in port.state().no_motion_reasons


@pytest.mark.asyncio
async def test_never_noted_battery_is_unknown(tmp_path: Path) -> None:
    clock = ManualClock(1_000_000_000_000)
    port = BridgeBodyPort(FakeClient(), BrainConfig(), clock=clock, log=CommandLog(None, clock))
    assert port.state().battery_pct is None


# ---- the monitor window of a turn ----------


@pytest.mark.asyncio
async def test_turn_logs_an_expected_duration_and_survives_a_lost_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def turn(_deg: float) -> None:
        return None

    port, _, log, _ = make(tmp_path, skills=BodySkills(turn=turn))
    port.set_calibrated(True)
    real_append = log.append

    def append(**kw: Any) -> Any:
        if kw.get("phase") == "end":
            raise OSError("disk full")
        return real_append(**kw)

    monkeypatch.setattr(log, "append", append)
    assert (await port.turn_toward(90.0, origin=OWNER, task_id="t")).ok
    start = next(r for r in log.recent() if r.phase == "start" and r.kind == "turn")
    per_chunk = limits_from_config(BrainConfig()).max_burst_s
    assert start.expected_duration_s == pytest.approx(3 * per_chunk)  # 90 degrees = 3 chunks of 30
    assert not any(r.phase == "end" for r in log.recent())
    assert log.commanded_at(start.mono_ns + int(4.0 * 1e9))  # the rest of the turn is commanded


# ---- the battery has its own window, above the BATTERY cadence ----------


@pytest.mark.asyncio
async def test_battery_at_the_bridge_cadence_keeps_motion_allowed(tmp_path: Path) -> None:
    """The bridge sends BATTERY every ~10 s; telemetry arrives every second."""
    port, client, _, clock = make(tmp_path)
    client.release.set()
    for cycle in range(5):
        for sec in range(1, 11):
            clock.advance(1.0)
            port.note_telemetry()
            if sec == 10:
                port.note_battery()
            elif sec in (3, 9):  # 3 s and 9 s after the last report
                res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id=f"c{cycle}s{sec}")
                assert res.ok, (cycle, sec, res.reason)
    # the reports stop: motion stays allowed until 35 s after the last one, then it is refused
    for _ in range(34):
        clock.advance(1.0)
        port.note_telemetry()
    assert (await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="late")).ok
    clock.advance(0.99)
    port.note_telemetry()
    assert port.state().battery_pct == 80.0  # 34.99 s since the last report
    clock.advance(0.02)
    port.note_telemetry()
    res = await port.drive(0.2, 0, 0.02, origin=OWNER, task_id="gone")
    assert res.reason == gr.BATTERY_UNKNOWN and port.state().battery_pct is None
    assert (await port.dock(origin=OWNER, task_id="d")).ok  # docking never needs the battery


@pytest.mark.asyncio
async def test_the_battery_window_comes_from_config(tmp_path: Path) -> None:
    cfg = BrainConfig.model_validate({"battery": {"stale_after_s": 20.0}})
    port, _, _, clock = make(tmp_path, cfg=cfg)
    clock.advance(19.9)
    port.note_telemetry()
    assert port.state().battery_pct == 80.0
    clock.advance(0.2)
    assert port.state().battery_pct is None
    assert BrainConfig().battery.stale_after_s == 35.0


# ---- a commanded dock stays commanded after its ACK ----------


@pytest.mark.asyncio
async def test_motion_while_the_robot_runs_its_own_dock_routine_is_commanded(
    tmp_path: Path,
) -> None:
    port, client, log, clock = make(tmp_path)
    assert (await port.dock(origin=OWNER, task_id="auto-dock")).ok  # END is written at the ACK
    assert any(r.phase == "end" and r.kind == "dock" for r in log.recent())
    clock.advance(20.0)  # the robot is still driving to the dock
    assert log.commanded_at(clock.monotonic_ns())
    assert client.docks == 1


# ---- a skill that swallows CancelledError cannot drive again ----------


@pytest.mark.asyncio
async def test_a_skill_that_swallows_cancellation_cannot_send_another_chunk(
    tmp_path: Path,
) -> None:
    holder: dict[str, Any] = {}

    async def turn(_deg: float) -> None:
        p: BridgeBodyPort = holder["port"]
        try:
            await p.skill_drive(0.2, 0.0, 5.0)  # chunk 1: interrupted by the STOP
        except asyncio.CancelledError:
            pass  # a careless hook swallows the cancellation (hooks must re-raise)
        try:
            await p.skill_drive(0.2, 0.0, 1.0)  # chunk 2, after the STOP
            holder["second"] = "drove"
        except pt.BodyRefused as exc:
            holder["second"] = exc.reason

    port, client, _, _ = make(tmp_path, skills=BodySkills(turn=turn))
    holder["port"] = port
    client.release.set()
    port.set_calibrated(True)
    holder["port"] = port
    client.release.clear()  # chunk 1 stays in flight until the STOP
    task = asyncio.ensure_future(port.turn_toward(90.0, origin=OWNER, task_id="turn"))
    await until(lambda: len(client.drives) == 1)
    await port.stop("stop turn")
    res = await asyncio.wait_for(task, 1.0)
    assert holder["second"] == pt.STOPPED
    assert len(client.drives) == 1  # chunk 2 never reached the client
    assert not res.ok and res.reason == pt.STOPPED
    assert port.halted
    assert gr.HALTED in port.state().no_motion_reasons
    again = await port.turn_toward(10.0, origin=OWNER, task_id="turn2")
    assert again.reason == gr.HALTED


@pytest.mark.asyncio
async def test_a_chunk_outside_a_running_skill_is_refused(tmp_path: Path) -> None:
    port, client, _, _ = make(tmp_path)
    client.release.set()
    with pytest.raises(pt.BodyRefused) as ei:
        await port.skill_drive(0.2, 0.0, 0.1)
    assert ei.value.reason == pt.NOT_IN_SKILL and client.drives == []


@pytest.mark.asyncio
async def test_skill_chunks_run_while_no_stop_has_happened(tmp_path: Path) -> None:
    seen: list[str] = []
    holder: dict[str, Any] = {}

    async def turn(_deg: float) -> None:
        for i in range(3):
            await holder["port"].skill_drive(0.2, 0.0, 0.01)
            seen.append(f"chunk{i}")

    port, client, _, _ = make(tmp_path, skills=BodySkills(turn=turn))
    holder["port"] = port
    client.release.set()
    port.set_calibrated(True)
    res = await port.turn_toward(90.0, origin=OWNER, task_id="turn")
    assert res.ok and seen == ["chunk0", "chunk1", "chunk2"] and len(client.drives) == 3
    # an over-cap chunk is refused
    seen.clear()

    async def bad(_deg: float) -> None:
        await holder["port"].skill_drive(0.9, 0.0, 0.01)

    port2, _, _, _ = make(tmp_path / "b", skills=BodySkills(turn=bad))
    holder["port"] = port2
    port2.set_calibrated(True)
    res2 = await port2.turn_toward(10.0, origin=OWNER, task_id="x")
    assert not res2.ok
