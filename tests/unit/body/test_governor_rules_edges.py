"""Tests added after a mutation-testing run on body/governor_rules.py: boundaries, exact
fields, texts."""

from __future__ import annotations

from dataclasses import replace

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.governor_rules import (
    BatteryTier,
    BodyView,
    CommandKind,
    Decision,
    HaltLatch,
    Limits,
    Mode,
    MotionRequest,
    SessionView,
    battery_tier,
    decide,
    effective_axis_cap,
)
from aibrain.core.events import Origin

pytestmark = pytest.mark.unit

LIM = Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=30, dock_pct=25, hard_pct=10)


def _view(**kw: object) -> BodyView:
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


def _req(kind: CommandKind = CommandKind.DRIVE, **kw: object) -> MotionRequest:
    base = MotionRequest(
        kind=kind,
        origin=Origin.OWNER_VERIFIED,
        ly=0.2,
        rx=0.0,
        duration_s=0.5,
        degrees=30.0 if kind is CommandKind.TURN else 0.0,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def _limits(**kw: object) -> Limits:
    return replace(LIM, **kw)  # type: ignore[arg-type]


# --- error texts (the operator reads them) ---


@pytest.mark.parametrize("args", [(0.0, None), (1.5, None), (0.5, 0.0), (0.5, 2.0)])
def test_effective_axis_cap_error_text(args: tuple[float, float | None]) -> None:
    with pytest.raises(ValueError) as ei:
        effective_axis_cap(*args)
    assert str(ei.value) == "an axis cap must be finite and in (0, 1]"


@pytest.mark.parametrize(
    ("kw", "text"),
    [
        ({"axis_cap": 0.0}, "axis_cap must be finite and in (0, 1]"),
        ({"max_burst_s": 0.0}, f"max_burst_s must be in (0, {gr.HARD_BURST_S}]"),
        ({"max_burst_s": gr.HARD_BURST_S + 0.1}, f"max_burst_s must be in (0, {gr.HARD_BURST_S}]"),
        ({"warn_pct": float("nan")}, "battery thresholds must be finite"),
        ({"dock_pct": 40}, "battery thresholds need warn_pct > dock_pct > hard_pct"),
    ],
)
def test_limits_error_text(kw: dict[str, object], text: str) -> None:
    with pytest.raises(ValueError) as ei:
        _limits(**kw)
    assert str(ei.value) == text


@pytest.mark.parametrize("field", ["stale_telemetry_s", "max_turn_deg"])
def test_limits_positive_fields_reject_zero_and_negative_and_accept_small_positive(
    field: str,
) -> None:
    text = f"{field} must be positive and finite"
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError) as ei:
            _limits(**{field: bad})
        assert str(ei.value) == text
    for good in (0.5, 1.0, 360.0):
        assert getattr(_limits(**{field: good}), field) == good


# --- Limits boundaries ---


def test_limits_accept_a_short_burst_and_the_burst_ceiling() -> None:
    assert _limits(max_burst_s=0.5).max_burst_s == 0.5
    assert _limits(max_burst_s=1.0).max_burst_s == 1.0
    assert _limits(max_burst_s=gr.HARD_BURST_S).max_burst_s == gr.HARD_BURST_S


def test_limits_accept_battery_thresholds_at_both_ends_of_0_100() -> None:
    assert _limits(warn_pct=100.0).warn_pct == 100.0
    assert _limits(hard_pct=0.0).hard_pct == 0.0
    assert _limits(hard_pct=0.5, dock_pct=25).hard_pct == 0.5
    with pytest.raises(ValueError):
        _limits(warn_pct=100.5)
    with pytest.raises(ValueError):
        _limits(hard_pct=-0.5)


def test_battery_tier_treats_a_bool_as_no_reading() -> None:
    # _is_num excludes bool on purpose; True must not read as 1 % (HARD)
    assert battery_tier(True, LIM) is BatteryTier.UNKNOWN  # type: ignore[arg-type]
    assert battery_tier(None, LIM) is BatteryTier.UNKNOWN
    assert battery_tier(1.0, LIM) is BatteryTier.HARD


# --- exact Decision fields ---


@pytest.mark.parametrize("origin", list(Origin))
def test_stop_decision_is_exactly_the_zero_decision(origin: Origin) -> None:
    got = decide(
        _req(CommandKind.STOP, origin=origin, ly=0.7, rx=0.7, duration_s=2.0, degrees=90.0),
        _view(halted=True, link_up=False),
        LIM,
    )
    assert got == Decision(
        allowed=True,
        reason=gr.STOP_ALWAYS_ALLOWED,
        reasons=(),
        kind=CommandKind.STOP,
        ly=0.0,
        rx=0.0,
        duration_s=0.0,
        degrees=0.0,
        notes=(),
    )


@pytest.mark.parametrize("kind", [CommandKind.DOCK, CommandKind.UNDOCK])
def test_an_allowed_dock_or_undock_carries_no_drive_values(kind: CommandKind) -> None:
    got = decide(
        _req(kind), _view(session=SessionView.ENGAGED, docked=kind is CommandKind.UNDOCK), LIM
    )
    assert got.allowed, got
    assert got.kind is kind
    assert (got.ly, got.rx, got.duration_s, got.degrees) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "kind", [CommandKind.DRIVE, CommandKind.TURN, CommandKind.DOCK, CommandKind.UNDOCK]
)
def test_a_refused_decision_keeps_its_kind_and_zeroes_every_value(kind: CommandKind) -> None:
    got = decide(_req(kind), _view(halted=True), LIM)
    assert not got.allowed
    assert got.kind is kind
    assert got.reason == got.reasons[0]
    assert (got.ly, got.rx, got.duration_s, got.degrees) == (0.0, 0.0, 0.0, 0.0)
    assert got.notes == ()


@pytest.mark.parametrize("kind", [CommandKind.DRIVE, CommandKind.TURN])
def test_an_allowed_decision_keeps_its_kind(kind: CommandKind) -> None:
    got = decide(_req(kind), _view(), LIM)
    assert got.allowed, got
    assert got.kind is kind


# --- axis cap boundary: equal to the cap is allowed, per axis ---


@pytest.mark.parametrize("cap", [0.3, 0.5, 1.0])
def test_an_axis_exactly_at_the_cap_is_allowed_and_just_over_is_refused(cap: float) -> None:
    lim = _limits(axis_cap=cap)
    at = cap + gr.AXIS_EPS
    over = cap + 1e-6
    for field in ("ly", "rx"):
        ok = decide(_req(**{field: at}), _view(), lim)
        assert ok.allowed, (field, ok)
        assert getattr(ok, field) == at
        no = decide(_req(**{field: over}), _view(), lim)
        assert not no.allowed
        assert gr.AXIS_OVER_CAP in no.reasons


# --- HaltLatch reason text ---


def test_halt_latch_reason_is_empty_when_clear() -> None:
    assert HaltLatch(halted=False).reason == ""
    latch = HaltLatch()
    assert latch.reason == "boot"
    latch.trip("why")
    assert latch.reason == "why"
    assert latch.clear(Origin.OWNER_VERIFIED) is True
    assert latch.halted is False
    assert latch.reason == ""
