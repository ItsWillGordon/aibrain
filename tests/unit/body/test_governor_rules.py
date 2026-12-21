"""Pure governor rules: battery floor, axis cap, invalid config, quiet session states.

Inputs are shapes the real port can produce: a BodyView built from the link client's state,
requests with the Origin enum, battery readings in 0..100. Every state of each safety decision is
switched over (session x kind, mode x armed, battery tier x kind, charging x docked).
"""

from __future__ import annotations

import ast
import itertools
import math
from dataclasses import replace
from pathlib import Path

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.governor_rules import (
    BatteryTier,
    BodyView,
    CommandKind,
    HaltLatch,
    Limits,
    Mode,
    MotionRequest,
    SessionView,
    battery_tier,
    decide,
    effective_axis_cap,
    state_reasons,
)
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]

LIM = Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=30, dock_pct=25, hard_pct=10)
ACTING = [Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED, Origin.HEARD_ADDRESSED, Origin.SYSTEM]
NOT_ACTING = [Origin.HEARD_AMBIENT, Origin.SEEN_TEXT, Origin.MESSAGE_OTHER]
MOTION = [CommandKind.DRIVE, CommandKind.TURN, CommandKind.DOCK, CommandKind.UNDOCK]


def view(**kw: object) -> BodyView:
    base = BodyView(
        halted=False,
        session=SessionView.ENGAGED,
        mode=Mode.RUNTIME,
        armed=False,
        config_valid=True,
        link_up=True,
        telemetry_age_s=0.1,
        lease_held=True,
        preempted=False,
        calibrated=True,
        battery_pct=80.0,
        charging=False,
        docked=False,
        vetoes=(),
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def req(kind: CommandKind = CommandKind.DRIVE, **kw: object) -> MotionRequest:
    base = MotionRequest(
        kind=kind,
        origin=Origin.OWNER_VERIFIED,
        ly=0.2,
        rx=0.0,
        duration_s=0.5,
        degrees=30.0 if kind is CommandKind.TURN else 0.0,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def refused(d: gr.Decision, reason: str) -> bool:
    return (not d.allowed) and reason in d.reasons and d.reason == d.reasons[0]


def test_baseline_drive_allowed() -> None:
    d = decide(req(), view(), LIM)
    assert d.allowed and d.reason == gr.OK and d.reasons == ()
    assert (d.ly, d.rx, d.duration_s) == (0.2, 0.0, 0.5) and d.notes == ()


# ---- STOP is never refused ----------


@pytest.mark.parametrize("origin", list(Origin))
def test_stop_always_allowed_from_every_origin(origin: Origin) -> None:
    worst = view(
        halted=True,
        session=SessionView.HALTED,
        mode=Mode.BUILD,
        config_valid=False,
        link_up=False,
        telemetry_age_s=None,
        lease_held=False,
        preempted=True,
        battery_pct=None,
        charging=True,
        docked=True,
        vetoes=("example_veto", "example_guard"),
    )
    d = decide(MotionRequest(CommandKind.STOP, origin), worst, LIM)
    assert d.allowed and d.reason == gr.STOP_ALWAYS_ALLOWED
    assert state_reasons(worst, LIM, CommandKind.STOP) == ()


# ---- origin ----------


@pytest.mark.parametrize("origin", ACTING)
def test_acting_origins_may_move(origin: Origin) -> None:
    # SYSTEM (console, API, development scripts) moves only when armed, also in RUNTIME; unarmed
    # it is refused (the full switch: tests/unit/body/test_runtime_console_unarmed.py)
    system = origin is Origin.SYSTEM
    assert decide(req(origin=origin), view(armed=system), LIM).allowed
    if system:
        assert decide(req(origin=origin), view(), LIM).reason == gr.CONSOLE_UNARMED


@pytest.mark.parametrize("origin", NOT_ACTING)
@pytest.mark.parametrize("kind", [*MOTION, CommandKind.LOOK])
def test_non_acting_origins_never_act(origin: Origin, kind: CommandKind) -> None:
    d = decide(req(kind, origin=origin), view(), LIM)
    assert refused(d, gr.ORIGIN_NOT_ALLOWED) and d.reason == gr.ORIGIN_NOT_ALLOWED
    assert (d.ly, d.rx, d.duration_s, d.degrees) == (0.0, 0.0, 0.0, 0.0)


# ---- mode x armed (BUILD needs the arm token) ----------


@pytest.mark.parametrize(("mode", "armed"), list(itertools.product(list(Mode), [False, True])))
def test_build_mode_needs_arm(mode: Mode, armed: bool) -> None:
    d = decide(req(), view(mode=mode, armed=armed), LIM)
    if mode is Mode.BUILD and not armed:
        assert refused(d, gr.BUILD_UNARMED)
    else:
        assert d.allowed


def test_look_is_not_motion_in_build() -> None:
    assert decide(req(CommandKind.LOOK), view(mode=Mode.BUILD, armed=False), LIM).allowed


# ---- invalid config ----------


@pytest.mark.parametrize("kind", MOTION)
def test_invalid_config_refuses_motion(kind: CommandKind) -> None:
    d = decide(req(kind), view(config_valid=False), LIM)
    assert refused(d, gr.INVALID_CONFIG)


# ---- halted latch and session states ----------


@pytest.mark.parametrize("kind", MOTION)
def test_halted_flag_refuses_every_motion(kind: CommandKind) -> None:
    assert refused(decide(req(kind), view(halted=True), LIM), gr.HALTED)


def test_look_allowed_while_halted() -> None:
    assert decide(req(CommandKind.LOOK), view(halted=True, session=SessionView.HALTED), LIM).allowed


def _expected(session: SessionView, kind: CommandKind) -> str | None:
    """The reason a (session, kind) pair is refused for, or None when the session allows it."""
    if session is SessionView.HALTED:
        return gr.HALTED
    if session is SessionView.IDLE_DOCKED:
        return None if kind is CommandKind.DOCK else gr.QUIET_IDLE_DOCKED
    if session is SessionView.DOCKING:
        busy = kind in (CommandKind.DRIVE, CommandKind.TURN, CommandKind.UNDOCK)
        return gr.DOCKING_IN_PROGRESS if busy else None
    if session is SessionView.ENGAGED:
        return None
    raise AssertionError(session)


@pytest.mark.parametrize("session", list(SessionView))
@pytest.mark.parametrize("kind", MOTION)
def test_session_state_by_kind(session: SessionView, kind: CommandKind) -> None:
    # off the dock, so only the session decides; undock needs the dock flags clear as well
    v = view(session=session, charging=False, docked=False)
    d = decide(req(kind), v, LIM)
    why = _expected(session, kind)
    if why is None:
        assert d.allowed, d.reasons
    else:
        assert refused(d, why) and why in d.reasons


def test_every_session_state_is_switched_over() -> None:
    assert {s.value for s in SessionView} == {s.value for s in SessionState}


def test_idle_docked_never_drives_or_turns_or_undocks() -> None:
    v = view(session=SessionView.IDLE_DOCKED, charging=True, docked=True)
    for kind in (CommandKind.DRIVE, CommandKind.TURN, CommandKind.UNDOCK):
        assert gr.QUIET_IDLE_DOCKED in decide(req(kind), v, LIM).reasons


# ---- link, telemetry, lease, preempt, vetoes ----------


@pytest.mark.parametrize("kind", [*MOTION, CommandKind.LOOK])
def test_link_down_refuses_everything_but_stop(kind: CommandKind) -> None:
    assert refused(decide(req(kind), view(link_up=False), LIM), gr.LINK_DOWN)


@pytest.mark.parametrize(
    ("age", "stale"),
    [
        (None, True),
        (0.0, False),
        (2.99, False),
        (3.0, False),  # exactly the limit is still fresh
        (3.01, True),
        (1e9, True),
        (math.nan, True),
        (math.inf, True),
        (-0.5, True),  # a clock that ran backwards is not a fresh reading
    ],
)
def test_telemetry_staleness_boundary(age: float | None, stale: bool) -> None:
    d = decide(req(), view(telemetry_age_s=age), LIM)
    assert (gr.TELEMETRY_STALE in d.reasons) is stale
    assert d.allowed is (not stale)


def test_stale_telemetry_does_not_block_look() -> None:
    assert decide(req(CommandKind.LOOK), view(telemetry_age_s=None), LIM).allowed


def test_no_lease_and_preempted() -> None:
    assert refused(decide(req(), view(lease_held=False), LIM), gr.NO_LEASE)
    assert refused(decide(req(), view(preempted=True), LIM), gr.PREEMPTED)


def test_active_vetoes_block_and_are_named() -> None:
    d = decide(req(), view(vetoes=("example_veto", "stop_capable")), LIM)
    assert not d.allowed
    assert "veto:example_veto" in d.reasons and "veto:stop_capable" in d.reasons


def test_reasons_accumulate_in_order() -> None:
    d = decide(
        req(origin=Origin.HEARD_AMBIENT),
        view(halted=True, link_up=False, preempted=True),
        LIM,
    )
    assert d.reasons[0] == gr.ORIGIN_NOT_ALLOWED
    assert {gr.HALTED, gr.LINK_DOWN, gr.PREEMPTED} <= set(d.reasons)


# ---- battery floor ----------


@pytest.mark.parametrize(
    ("pct", "tier"),
    [
        (None, BatteryTier.UNKNOWN),
        (math.nan, BatteryTier.UNKNOWN),
        (-1.0, BatteryTier.UNKNOWN),
        (100.5, BatteryTier.UNKNOWN),
        (0.0, BatteryTier.HARD),
        (9.99, BatteryTier.HARD),
        (10.0, BatteryTier.DOCK),  # below hard_pct is hard; hard_pct itself is not
        (25.0, BatteryTier.DOCK),  # at dock_pct the reflex docks
        (25.01, BatteryTier.WARN),
        (30.0, BatteryTier.WARN),  # at warn_pct it warns
        (30.01, BatteryTier.OK),
        (100.0, BatteryTier.OK),
    ],
)
def test_battery_tier_boundaries(pct: float | None, tier: BatteryTier) -> None:
    assert battery_tier(pct, LIM) is tier


@pytest.mark.parametrize("tier_pct", [(BatteryTier.HARD, 5.0), (BatteryTier.UNKNOWN, None)])
@pytest.mark.parametrize("kind", MOTION)
def test_below_hard_only_dock_moves(
    tier_pct: tuple[BatteryTier, float | None], kind: CommandKind
) -> None:
    tier, pct = tier_pct
    reason = gr.BATTERY_HARD if tier is BatteryTier.HARD else gr.BATTERY_UNKNOWN
    d = decide(req(kind), view(battery_pct=pct), LIM)
    if kind is CommandKind.DOCK:
        assert d.allowed
    else:
        assert refused(d, reason)


@pytest.mark.parametrize(
    ("pct", "note"),
    [
        (80.0, None),
        (30.0, gr.NOTE_BATTERY_WARN),
        (25.0, gr.NOTE_BATTERY_DOCK_DUE),
        (10.0, gr.NOTE_BATTERY_DOCK_DUE),
    ],
)
def test_battery_notes_do_not_refuse(pct: float, note: str | None) -> None:
    d = decide(req(), view(battery_pct=pct), LIM)
    assert d.allowed
    assert (note in d.notes) if note else not any(n.startswith("battery") for n in d.notes)


def test_sf6_property_no_non_dock_motion_below_hard() -> None:
    pcts = [None, 0.0, 5.0, 9.99, 10.0, 10.01, 24.0, 25.0, 50.0, 100.0]
    for pct, kind, session, charging in itertools.product(
        pcts, MOTION, list(SessionView), [False, True, None]
    ):
        d = decide(req(kind), view(battery_pct=pct, session=session, charging=charging), LIM)
        if d.allowed and kind is not CommandKind.DOCK:
            assert pct is not None and pct >= LIM.hard_pct


# ---- on the dock ----------


@pytest.mark.parametrize(
    ("charging", "docked"), list(itertools.product([False, True, None], repeat=2))
)
def test_docked_or_charging_vetoes_drive_and_turn_but_not_undock(
    charging: bool | None, docked: bool | None
) -> None:
    on_dock = charging is True or docked is True
    v = view(charging=charging, docked=docked)
    for kind in (CommandKind.DRIVE, CommandKind.TURN):
        assert (gr.DOCKED_CHARGING in decide(req(kind), v, LIM).reasons) is on_dock
    assert decide(req(CommandKind.UNDOCK), v, LIM).allowed
    d = decide(req(CommandKind.DOCK), v, LIM)
    assert (gr.ALREADY_DOCKED in d.reasons) is on_dock


# ---- calibration ----------


def test_turn_needs_calibration_drive_does_not() -> None:
    assert refused(decide(req(CommandKind.TURN), view(calibrated=False), LIM), gr.UNCALIBRATED)
    assert decide(req(CommandKind.DRIVE), view(calibrated=False), LIM).allowed
    assert decide(req(CommandKind.TURN), view(calibrated=True), LIM).allowed


# ---- numbers: finite, duration, clamp ----------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["ly", "rx"])
def test_non_finite_axis_refused_as_over_cap(bad: float, field: str) -> None:
    d = decide(req(ly=bad) if field == "ly" else req(rx=bad), view(), LIM)
    assert refused(d, gr.AXIS_OVER_CAP) and gr.NOT_FINITE in d.reasons
    assert (d.ly, d.rx, d.duration_s) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_duration_refused(bad: float) -> None:
    d = decide(req(duration_s=bad), view(), LIM)
    assert refused(d, gr.NOT_FINITE) and (d.ly, d.rx, d.duration_s) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_turn_refused(bad: float) -> None:
    assert refused(decide(req(CommandKind.TURN, degrees=bad), view(), LIM), gr.NOT_FINITE)


@pytest.mark.parametrize(
    ("dur", "reason"),
    [
        (-1.0, gr.BAD_DURATION),
        (0.0, gr.BAD_DURATION),
        (1e9, gr.BURST_TOO_LONG),
        (1.5001, gr.BURST_TOO_LONG),
        (3.0, gr.BURST_TOO_LONG),
    ],
)
def test_duration_edges_refused(dur: float, reason: str) -> None:
    assert refused(decide(req(duration_s=dur), view(), LIM), reason)


def test_duration_at_cap_allowed() -> None:
    assert decide(req(duration_s=1.5), view(), LIM).allowed
    assert decide(req(duration_s=0.001), view(), LIM).allowed


@pytest.mark.parametrize(
    ("cap", "ly", "rx"),
    [
        (1.0, 1.0, -1.0),  # the owner's cap: 1.0 passes unchanged
        (1.0, 0.7, 0.0),
        (0.4, 0.4, 0.4),
        (0.4, -0.4, 0.39),
        (0.25, 0.25, -0.25),
        (0.25, 0.0, 0.0),
        (0.3, 0.1 * 3, 0.0),  # float noise on the cap itself is not "over"
    ],
)
def test_axis_within_cap_passes_unchanged(cap: float, ly: float, rx: float) -> None:
    d = decide(req(ly=ly, rx=rx), view(), replace(LIM, axis_cap=cap))
    assert d.allowed and (d.ly, d.rx) == (ly, rx)


@pytest.mark.parametrize(
    ("cap", "ly", "rx"),
    [
        (1.0, 30.0, 0.0),  # a unit slip (cm/s, degrees) is a refusal, not a full-speed drive
        (1.0, 0.0, -1e9),
        (1.0, 1.0001, 0.0),
        (0.4, 1.0, 0.4),
        (0.4, -0.5, 0.39),
        (0.25, 0.25, -0.26),
    ],
)
def test_axis_over_cap_is_refused_never_clamped(cap: float, ly: float, rx: float) -> None:
    d = decide(req(ly=ly, rx=rx), view(), replace(LIM, axis_cap=cap))
    assert refused(d, gr.AXIS_OVER_CAP) and (d.ly, d.rx, d.duration_s) == (0.0, 0.0, 0.0)
    assert not hasattr(gr, "NOTE_CLAMPED") and not hasattr(d, "clamped")


@pytest.mark.parametrize(
    ("ly", "slow"),
    [(0.5, False), (0.5001, True), (-0.9, True), (0.2, False), (1.0, True)],
)
def test_stops_above_half_speed_are_recorded_not_refused(ly: float, slow: bool) -> None:
    d = decide(req(ly=ly), view(), LIM)
    assert d.allowed
    assert (gr.NOTE_SLOW_STOP in d.notes) is slow


def test_slow_stop_note_follows_the_cap() -> None:
    d = decide(req(ly=0.4), view(), replace(LIM, axis_cap=0.4))
    assert d.allowed and gr.NOTE_SLOW_STOP not in d.notes
    assert not decide(req(ly=1.0), view(), replace(LIM, axis_cap=0.4)).allowed


@pytest.mark.parametrize(
    ("deg", "reason"),
    [(0.0, gr.BAD_DEGREES), (361.0, gr.TURN_TOO_LARGE), (-1e9, gr.TURN_TOO_LARGE)],
)
def test_turn_degree_edges(deg: float, reason: str) -> None:
    assert refused(decide(req(CommandKind.TURN, degrees=deg), view(), LIM), reason)


def test_turn_extremes_allowed() -> None:
    assert decide(req(CommandKind.TURN, degrees=-360.0), view(), LIM).degrees == -360.0
    assert decide(req(CommandKind.TURN, degrees=0.5), view(), LIM).allowed


def test_refusal_zeroes_the_outputs() -> None:
    d = decide(req(ly=0.3, rx=0.3), view(halted=True), LIM)
    assert not d.allowed and (d.ly, d.rx, d.duration_s, d.degrees) == (0.0, 0.0, 0.0, 0.0)


# ---- limits and effective cap ----------


def test_effective_axis_cap_is_the_lower_read_value() -> None:
    assert effective_axis_cap(1.0) == 1.0
    assert effective_axis_cap(1.0, 1.0) == 1.0
    assert effective_axis_cap(0.4, 1.0) == 0.4
    assert effective_axis_cap(1.0, 0.25) == 0.25


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01, math.nan, math.inf])
def test_effective_axis_cap_rejects_bad_values(bad: float) -> None:
    with pytest.raises(ValueError):
        effective_axis_cap(bad)
    with pytest.raises(ValueError):
        effective_axis_cap(1.0, bad)


def test_limits_validation() -> None:
    for kw in (
        {"axis_cap": 0.0},
        {"axis_cap": 1.1},
        {"axis_cap": math.nan},
        {"max_burst_s": 0.0},
        {"max_burst_s": 3.01},
        {"warn_pct": 25},
        {"dock_pct": 10},
        {"hard_pct": -1},
        {"warn_pct": 101},
        {"stale_telemetry_s": 0.0},
        {"max_turn_deg": math.inf},
    ):
        with pytest.raises(ValueError):
            replace(LIM, **kw)  # type: ignore[arg-type]
    assert replace(LIM, max_burst_s=3.0).max_burst_s == 3.0


def test_default_config_values_build_valid_limits() -> None:
    from aibrain.core.config import BrainConfig

    cfg = BrainConfig()
    lim = Limits(
        axis_cap=cfg.body.max_axis,
        max_burst_s=cfg.body.max_burst_s,
        warn_pct=cfg.battery.warn_pct,
        dock_pct=cfg.battery.dock_pct,
        hard_pct=cfg.battery.hard_pct,
    )
    assert lim.axis_cap == cfg.body.max_axis


# ---- state-level reasons ----------


def test_state_reasons_match_decide_for_drive() -> None:
    v = view(link_up=False, preempted=True, vetoes=("example_guard",))
    assert set(state_reasons(v, LIM, CommandKind.DRIVE)) == {
        gr.LINK_DOWN,
        gr.PREEMPTED,
        "veto:example_guard",
    }
    assert state_reasons(view(), LIM, CommandKind.DRIVE) == ()


# ---- the halted latch ----------


def test_latch_starts_set_and_any_stop_sets_it() -> None:
    assert HaltLatch().halted
    latch = HaltLatch(False)
    assert not latch.halted
    latch.trip("stop")
    assert latch.halted and latch.reason == "stop"


@pytest.mark.parametrize("origin", list(Origin))
def test_latch_clears_only_for_owner_tier(origin: Origin) -> None:
    latch = HaltLatch()
    cleared = latch.clear(origin)
    assert cleared is (origin in (Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED))
    assert latch.halted is (not cleared)


def test_latch_console_resume_only_with_system_origin() -> None:
    latch = HaltLatch()
    assert not latch.clear(Origin.SYSTEM)  # an internal SYSTEM emitter cannot resume
    assert latch.halted
    assert not latch.clear(Origin.HEARD_ADDRESSED, console=True)
    assert latch.clear(Origin.SYSTEM, console=True) and not latch.halted


# ---- purity, and only DRIVE setpoints ----------


def test_only_core_events_is_imported_from_the_project() -> None:
    tree = ast.parse((ROOT / "src/aibrain/body/governor_rules.py").read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    assert {m for m in mods if m.startswith("aibrain")} == {"aibrain.core.events"}


@pytest.mark.parametrize("name", ["port.py", "governor_rules.py", "command_log.py"])
def test_no_move_message_is_referenced(name: str) -> None:
    text = (ROOT / "src/aibrain/body" / name).read_text(encoding="utf-8")
    for needle in ("/move", "_wire", "move_for", "MOVE_"):
        assert needle not in text, needle


def test_exhaustive_grid_never_allows_against_a_veto() -> None:
    for kind, halted, link, lease, pre, vet, cfg_ok in itertools.product(
        MOTION,
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [(), ("v",)],
        [False, True],
    ):
        d = decide(
            req(kind),
            view(
                halted=halted,
                link_up=link,
                lease_held=lease,
                preempted=pre,
                vetoes=vet,
                config_valid=cfg_ok,
                charging=False,
                docked=False,
            ),
            LIM,
        )
        if halted or not link or not lease or pre or vet or not cfg_ok:
            assert not d.allowed
