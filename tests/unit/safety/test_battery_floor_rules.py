"""The battery floor, rules side.

Never a non-dock motion below hard_pct; an unknown or stale battery refuses non-dock motion
(stale after cfg.battery.stale_after_s); low battery always docks; warn and dock tiers allow the
motion with a note. The dock-retry counter (dock_retries then needs_human) belongs to the reflexes
and is tested in tests/unit/body/test_reflexes.py.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.command_log import CommandLog
from aibrain.body.governor_rules import BatteryTier as T
from aibrain.body.governor_rules import CommandKind as K
from aibrain.body.link_api import ClientState
from aibrain.body.port import BridgeBodyPort, parse_battery
from aibrain.core.clock import ManualClock
from aibrain.core.config import BatteryCfg, BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED
LIM = gr.Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=30, dock_pct=25, hard_pct=10)
NON_DOCK_MOTION = (K.DRIVE, K.TURN, K.UNDOCK)


def _view(pct: float | None, **kw: Any) -> gr.BodyView:
    base: dict[str, Any] = {
        "halted": False,
        "session": gr.SessionView.ENGAGED,
        "mode": gr.Mode.RUNTIME,
        "armed": False,
        "config_valid": True,
        "link_up": True,
        "telemetry_age_s": 0.1,
        "lease_held": True,
        "preempted": False,
        "calibrated": True,
        "battery_pct": pct,
        "charging": False,
        "docked": False,
    }
    base.update(kw)
    return gr.BodyView(**base)


def _req(kind: K) -> gr.MotionRequest:
    return gr.MotionRequest(kind, OWNER, ly=0.2, rx=0.0, duration_s=0.5, degrees=20.0)


# ---- tier boundaries ----------


@pytest.mark.parametrize(
    "pct,tier",
    [
        (100.0, T.OK),
        (30.01, T.OK),
        (30.0, T.WARN),
        (25.01, T.WARN),
        (25.0, T.DOCK),
        (10.0, T.DOCK),
        (9.99, T.HARD),
        (0.0, T.HARD),
        (None, T.UNKNOWN),
        (float("nan"), T.UNKNOWN),
        (float("inf"), T.UNKNOWN),
        (-0.1, T.UNKNOWN),
        (100.5, T.UNKNOWN),
    ],
)
def test_tier_boundaries(pct: float | None, tier: T) -> None:
    assert gr.battery_tier(pct, LIM) is tier


def test_tier_follows_the_configured_thresholds() -> None:
    lim = gr.Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=50, dock_pct=40, hard_pct=20)
    assert gr.battery_tier(50, lim) is T.WARN and gr.battery_tier(51, lim) is T.OK
    assert gr.battery_tier(40, lim) is T.DOCK and gr.battery_tier(41, lim) is T.WARN
    assert gr.battery_tier(19.9, lim) is T.HARD and gr.battery_tier(20, lim) is T.DOCK


@pytest.mark.parametrize(
    "warn,dock,hard", [(30, 30, 10), (25, 30, 10), (30, 25, 25), (101, 25, 10)]
)
def test_limits_reject_misordered_thresholds(warn: float, dock: float, hard: float) -> None:
    with pytest.raises(ValueError):
        gr.Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=warn, dock_pct=dock, hard_pct=hard)


# ---- decisions switched over every tier and kind ----------

EXPECT = {
    # tier: (refusal reason for non-dock motion or None, note on drive/turn)
    T.OK: (None, None),
    T.WARN: (None, gr.NOTE_BATTERY_WARN),
    T.DOCK: (None, gr.NOTE_BATTERY_DOCK_DUE),
    T.HARD: (gr.BATTERY_HARD, None),
    T.UNKNOWN: (gr.BATTERY_UNKNOWN, None),
}
PCT = {T.OK: 80.0, T.WARN: 28.0, T.DOCK: 20.0, T.HARD: 5.0, T.UNKNOWN: None}


@pytest.mark.parametrize("tier", list(T))
@pytest.mark.parametrize("kind", [K.DRIVE, K.TURN, K.UNDOCK, K.DOCK, K.LOOK])
def test_tier_by_kind_matrix(tier: T, kind: K) -> None:
    assert set(EXPECT) == set(T)  # every tier has an expectation
    refusal, note = EXPECT[tier]
    d = gr.decide(_req(kind), _view(PCT[tier]), LIM)
    if kind in (K.DOCK, K.LOOK) or refusal is None:
        assert d.allowed and d.reason == gr.OK, (tier, kind, d.reasons)
        if kind in (K.DRIVE, K.TURN) and note is not None:
            assert note in d.notes
        if tier in (T.OK, T.HARD, T.UNKNOWN):
            assert gr.NOTE_BATTERY_WARN not in d.notes and gr.NOTE_BATTERY_DOCK_DUE not in d.notes
    else:
        assert not d.allowed and refusal in d.reasons
        assert (d.ly, d.rx, d.degrees, d.duration_s) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("tier", list(T))
@pytest.mark.parametrize("origin", list(Origin))
def test_stop_is_allowed_at_every_tier_and_origin(tier: T, origin: Origin) -> None:
    d = gr.decide(gr.MotionRequest(K.STOP, origin), _view(PCT[tier], halted=True), LIM)
    assert d.allowed and d.reason == gr.STOP_ALWAYS_ALLOWED


def test_property_no_non_dock_motion_below_hard_pct_or_when_unknown() -> None:
    """Sweep the whole 0-100 range and the unusable readings, every kind, every session."""
    readings: list[float | None] = [i / 4 for i in range(0, 401)]
    readings += [None, float("nan"), float("inf"), -1.0, 101.0]
    for pct, kind, session in itertools.product(readings, NON_DOCK_MOTION, gr.SessionView):
        d = gr.decide(_req(kind), _view(pct, session=session), LIM)
        known_ok = pct is not None and pct == pct and 0.0 <= pct <= 100.0
        if not known_ok or pct < LIM.hard_pct:  # type: ignore[operator]
            assert not d.allowed, (pct, kind, session)


def test_low_battery_always_docks_from_every_session_that_may_dock() -> None:
    for pct in (9.99, 5.0, 0.0):
        for session in (gr.SessionView.ENGAGED, gr.SessionView.IDLE_DOCKED, gr.SessionView.DOCKING):
            d = gr.decide(_req(K.DOCK), _view(pct, session=session), LIM)
            assert d.allowed, (pct, session, d.reasons)
        d = gr.decide(_req(K.DOCK), _view(pct, session=gr.SessionView.HALTED), LIM)
        assert not d.allowed and gr.HALTED in d.reasons  # a halted body waits for the owner


def test_dock_with_unknown_battery_is_allowed() -> None:
    assert gr.decide(_req(K.DOCK), _view(None), LIM).allowed


def test_dock_on_the_dock_is_already_docked_even_at_hard() -> None:
    for pct in (80.0, 5.0, None):
        d = gr.decide(_req(K.DOCK), _view(pct, docked=True, charging=True), LIM)
        assert not d.allowed and gr.ALREADY_DOCKED in d.reasons


def test_reasons_accumulate_with_other_refusals() -> None:
    d = gr.decide(_req(K.DRIVE), _view(5.0, lease_held=False), LIM)
    assert gr.BATTERY_HARD in d.reasons and gr.NO_LEASE in d.reasons


# ---- parse_battery: the shapes the bridge produces ----------


def test_parse_battery_shapes() -> None:
    assert parse_battery({"percent": 80, "charging": 0, "amps": 0.1}) == (80.0, False)
    assert parse_battery({"percent": 12.5, "charging": 1}) == (12.5, True)
    assert parse_battery(None) == (None, None)
    assert parse_battery({}) == (None, None)
    for bad in (True, "50", None, 101, -1, float("nan"), float("inf")):
        assert parse_battery({"percent": bad, "charging": 0})[0] is None, bad
    assert parse_battery({"percent": 50, "charging": 2})[1] is None
    assert parse_battery({"percent": 50, "charging": "1"})[1] is None


# ---- port: staleness is cfg.battery.stale_after_s ----------


class FakeClient:
    def __init__(self) -> None:
        self.state = ClientState.CONNECTED
        self.lease_id: int | None = 7
        self.batt: dict[str, Any] | None = {"percent": 80, "charging": 0}
        self.drives: list[tuple[float, float]] = []
        self.docks = 0

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        self.drives.append((ly, rx))

    async def stop(self) -> bool:
        return True

    async def dock(self) -> dict[str, Any]:
        self.docks += 1
        return {"kind": "ACK"}

    def battery(self) -> dict[str, Any] | None:
        return dict(self.batt) if self.batt is not None else None

    def dock_state(self) -> dict[str, Any]:
        return {"state": 2, "routine": None}


def _make(
    tmp_path: Path, stale_after_s: float | None = None
) -> tuple[BridgeBodyPort, FakeClient, ManualClock, BrainConfig]:
    clock = ManualClock(1_000_000_000_000)
    client = FakeClient()
    cfg = (
        BrainConfig()
        if stale_after_s is None
        else BrainConfig(battery=BatteryCfg(stale_after_s=stale_after_s))
    )
    port = BridgeBodyPort(
        client, cfg, clock=clock, log=CommandLog(tmp_path / "commands.jsonl", clock)
    )
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED, "s1")
    port.note_telemetry()
    port.note_battery()
    assert port.resume(OWNER)
    return port, client, clock, cfg


def test_default_stale_window_is_above_the_bridge_cadence() -> None:
    assert BrainConfig().battery.stale_after_s == 35.0  # BATTERY cadence is ~10 s


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_after_s", [None, 20.0, 60.0])  # 20 s is the config minimum
async def test_battery_is_fresh_up_to_and_unknown_after_stale_after_s(
    tmp_path: Path, stale_after_s: float | None
) -> None:
    port, client, clock, cfg = _make(tmp_path, stale_after_s)
    window = cfg.battery.stale_after_s
    for step in range(int(window) // 2):  # telemetry stays fresh (3 s window)
        clock.advance(2.0)
        port.note_telemetry()
        assert port.state().battery_pct == 80.0, step
    clock.advance(window - 2.0 * (int(window) // 2))  # exactly at the window
    port.note_telemetry()
    assert port.state().battery_pct == 80.0
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="t1")
    assert res.ok
    clock.advance(0.5)  # just past it
    port.note_telemetry()
    st = port.state()
    assert st.battery_pct is None and st.charging is None
    assert gr.BATTERY_UNKNOWN in st.no_motion_reasons
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="t2")
    assert not res.ok and res.reason == gr.BATTERY_UNKNOWN
    assert client.drives == [(0.2, 0.0)]  # only the fresh one


@pytest.mark.asyncio
async def test_a_fresh_battery_event_restores_motion(tmp_path: Path) -> None:
    port, _client, clock, _ = _make(tmp_path)
    clock.advance(40.0)
    port.note_telemetry()
    assert not (await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="a")).ok
    port.note_battery()
    assert (await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="b")).ok


@pytest.mark.asyncio
async def test_stale_battery_still_allows_dock(tmp_path: Path) -> None:
    port, client, clock, _ = _make(tmp_path)
    clock.advance(40.0)
    port.note_telemetry()
    res = await port.dock(origin=OWNER, task_id="d1")
    assert res.ok and client.docks == 1


@pytest.mark.asyncio
async def test_bridge_info_battery_stale_makes_it_unknown_until_a_fresh_event(
    tmp_path: Path,
) -> None:
    port, client, _, _ = _make(tmp_path)
    port.note_info({"battery_stale": True})
    assert port.state().battery_pct is None
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="a")
    assert not res.ok and res.reason == gr.BATTERY_UNKNOWN and client.drives == []
    port.note_battery()
    assert port.state().battery_pct == 80.0


@pytest.mark.asyncio
async def test_no_battery_value_at_all_is_unknown(tmp_path: Path) -> None:
    port, client, _, _ = _make(tmp_path)
    client.batt = None
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="a")
    assert not res.ok and res.reason == gr.BATTERY_UNKNOWN and client.drives == []


@pytest.mark.asyncio
async def test_never_heard_a_battery_event_uses_the_info_reading_while_fresh(
    tmp_path: Path,
) -> None:
    clock = ManualClock(1_000_000_000_000)
    client = FakeClient()
    cfg = BrainConfig()
    port = BridgeBodyPort(client, cfg, clock=clock, log=CommandLog(None, clock))
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED, "s1")
    port.note_telemetry()
    assert port.resume(OWNER)
    assert port.state().battery_pct is None  # nothing heard yet
    port.note_info({"battery": {"percent": 60, "charging": 0}})
    assert port.state().battery_pct == 60.0
    clock.advance(cfg.battery.stale_after_s + 1.0)
    assert port.state().battery_pct is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pct,ok,reason",
    [(9.9, False, gr.BATTERY_HARD), (10.0, True, ""), (25.0, True, ""), (80.0, True, "")],
)
async def test_port_applies_the_configured_floor(
    tmp_path: Path, pct: float, ok: bool, reason: str
) -> None:
    port, client, _, _ = _make(tmp_path)
    client.batt = {"percent": pct, "charging": 0}
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="a")
    assert res.ok is ok and res.reason == reason
    assert (len(client.drives) == 1) is ok


@pytest.mark.asyncio
async def test_port_hard_battery_still_docks_and_notes_on_warn(tmp_path: Path) -> None:
    port, client, _, _ = _make(tmp_path)
    client.batt = {"percent": 4, "charging": 0}
    assert (await port.dock(origin=OWNER, task_id="d")).ok
    client.batt = {"percent": 28, "charging": 0}
    res = await port.drive(0.2, 0.0, 0.01, origin=OWNER, task_id="w")
    assert res.ok and res.decision is not None and gr.NOTE_BATTERY_WARN in res.decision.notes


def test_custom_thresholds_flow_from_config_to_limits() -> None:
    from aibrain.body.port import limits_from_config

    cfg = BrainConfig(battery=BatteryCfg(warn_pct=50, dock_pct=40, hard_pct=20))
    lim = limits_from_config(cfg)
    assert (lim.warn_pct, lim.dock_pct, lim.hard_pct) == (50, 40, 20)
