"""An over-cap axis is REFUSED, never clamped.

The driving cap is config body.max_axis; the link's policy_cap may lower it; nothing lower is
built in. An axis above the cap, or not a finite number, is refused with axis_over_cap and nothing
is sent. Only DRIVE setpoints exist: skills drive through port.skill_drive and are held to the
same cap.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body import port as pt
from aibrain.body.command_log import CommandLog
from aibrain.body.link_api import ClientState
from aibrain.body.port import BodySkills, BridgeBodyPort, limits_from_config
from aibrain.core.clock import ManualClock
from aibrain.core.config import BodyCfg, BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED
INF = float("inf")
NAN = float("nan")


def _limits(cap: float = 1.0) -> gr.Limits:
    return gr.Limits(axis_cap=cap, max_burst_s=1.5, warn_pct=30, dock_pct=25, hard_pct=10)


def _view() -> gr.BodyView:
    return gr.BodyView(
        halted=False,
        session=gr.SessionView.ENGAGED,
        mode=gr.Mode.RUNTIME,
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
    )


def _drive(ly: float, rx: float, dur: float = 0.5) -> gr.MotionRequest:
    return gr.MotionRequest(gr.CommandKind.DRIVE, OWNER, ly=ly, rx=rx, duration_s=dur)


# ---- rules level ----------


@pytest.mark.parametrize("ly,rx", [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, -1.0)])
def test_owner_cap_1_0_allows_full_axis_unchanged(ly: float, rx: float) -> None:
    d = gr.decide(_drive(ly, rx), _view(), _limits(1.0))
    assert d.allowed and d.reason == gr.OK
    assert (d.ly, d.rx) == (ly, rx)


@pytest.mark.parametrize(
    "ly,rx",
    [(1.01, 0.0), (-1.01, 0.0), (0.0, 1.5), (0.0, -1.5), (1e9, 0.0), (0.0, -1e9), (2.0, 2.0)],
)
def test_over_cap_at_1_0_is_refused_not_clamped(ly: float, rx: float) -> None:
    d = gr.decide(_drive(ly, rx), _view(), _limits(1.0))
    assert not d.allowed
    assert d.reason == gr.AXIS_OVER_CAP and gr.AXIS_OVER_CAP in d.reasons
    assert (d.ly, d.rx, d.duration_s, d.degrees) == (0.0, 0.0, 0.0, 0.0)  # nothing to send


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
@pytest.mark.parametrize("which", ["ly", "rx"])
def test_non_finite_axis_is_refused(bad: float, which: str) -> None:
    ly, rx = (bad, 0.2) if which == "ly" else (0.2, bad)
    d = gr.decide(_drive(ly, rx), _view(), _limits(1.0))
    assert not d.allowed
    assert gr.AXIS_OVER_CAP in d.reasons and gr.NOT_FINITE in d.reasons
    assert (d.ly, d.rx) == (0.0, 0.0)


def test_non_numbers_and_bools_are_refused() -> None:
    for bad in (None, "0.3", True, [0.3]):
        d = gr.decide(_drive(bad, 0.0), _view(), _limits(1.0))  # type: ignore[arg-type]
        assert not d.allowed and gr.AXIS_OVER_CAP in d.reasons


@pytest.mark.parametrize("cap", [0.5, 0.3, 0.1, 0.05])
def test_lowered_policy_cap_boundary(cap: float) -> None:
    lim = _limits(cap)
    at = gr.decide(_drive(cap, -cap), _view(), lim)
    assert at.allowed and (at.ly, at.rx) == (cap, -cap)
    over = gr.decide(_drive(cap + 0.01, 0.0), _view(), lim)
    assert not over.allowed and over.reason == gr.AXIS_OVER_CAP
    assert (over.ly, over.rx) == (0.0, 0.0)  # not clamped to cap
    over_rx = gr.decide(_drive(0.0, -(cap + 0.01)), _view(), lim)
    assert not over_rx.allowed and over_rx.reason == gr.AXIS_OVER_CAP


def test_float_noise_on_the_cap_is_not_over() -> None:
    d = gr.decide(_drive(0.1 * 3, 0.0), _view(), _limits(0.3))
    assert d.allowed and d.ly == pytest.approx(0.3)


def test_value_that_was_fine_at_1_0_is_refused_when_cap_is_lowered() -> None:
    req = _drive(0.8, 0.0)
    assert gr.decide(req, _view(), _limits(1.0)).allowed
    d = gr.decide(req, _view(), _limits(0.5))
    assert not d.allowed and d.reason == gr.AXIS_OVER_CAP and d.ly == 0.0


def test_slow_stop_note_above_half_is_a_note_never_a_refusal() -> None:
    hi = gr.decide(_drive(0.51, 0.0), _view(), _limits(1.0))
    assert hi.allowed and gr.NOTE_SLOW_STOP in hi.notes
    at = gr.decide(_drive(0.5, 0.5), _view(), _limits(1.0))
    assert at.allowed and gr.NOTE_SLOW_STOP not in at.notes


def test_stop_ignores_every_axis_rule() -> None:
    d = gr.decide(gr.MotionRequest(gr.CommandKind.STOP, Origin.HEARD_AMBIENT), _view(), _limits())
    assert d.allowed and d.reason == gr.STOP_ALWAYS_ALLOWED


def test_effective_axis_cap_is_the_lower_of_the_read_values() -> None:
    assert gr.effective_axis_cap(1.0) == 1.0
    assert gr.effective_axis_cap(1.0, 0.5) == 0.5
    assert gr.effective_axis_cap(0.4, 1.0) == 0.4
    assert gr.effective_axis_cap(0.4, 0.4) == 0.4


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01, NAN, INF, True])
def test_effective_axis_cap_rejects_unusable_caps(bad: Any) -> None:
    with pytest.raises(ValueError):
        gr.effective_axis_cap(bad, None)
    with pytest.raises(ValueError):
        gr.effective_axis_cap(1.0, bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, 1.5, NAN, INF])
def test_limits_reject_unusable_axis_cap(bad: float) -> None:
    with pytest.raises(ValueError):
        _limits(bad)


def test_nothing_below_the_read_value_is_built_in() -> None:
    cfg = BrainConfig(body=BodyCfg(max_axis=1.0))
    assert limits_from_config(cfg).axis_cap == 1.0
    assert limits_from_config(cfg, 0.5).axis_cap == 0.5
    assert limits_from_config(cfg, 0.05).axis_cap == 0.05
    assert limits_from_config(BrainConfig()).axis_cap == 0.4  # the config default, as read


def test_every_origin_that_may_not_act_is_refused_before_any_axis_is_sent() -> None:
    for origin in Origin:
        d = gr.decide(
            gr.MotionRequest(gr.CommandKind.DRIVE, origin, ly=0.2, rx=0.0, duration_s=0.5),
            _view(),
            _limits(),
        )
        if origin in (Origin.HEARD_AMBIENT, Origin.SEEN_TEXT, Origin.MESSAGE_OTHER):
            assert not d.allowed and d.reason == gr.ORIGIN_NOT_ALLOWED
            assert (d.ly, d.rx) == (0.0, 0.0)


# ---- port level ----------


class FakeClient:
    def __init__(self) -> None:
        self.state = ClientState.CONNECTED
        self.lease_id: int | None = 7
        self.drives: list[tuple[float, float]] = []
        self.stops = 0

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        self.drives.append((ly, rx))

    async def stop(self) -> bool:
        self.stops += 1
        return True

    async def dock(self) -> dict[str, Any]:
        return {"kind": "ACK"}

    def battery(self) -> dict[str, Any] | None:
        return {"percent": 80, "charging": 0}

    def dock_state(self) -> dict[str, Any]:
        return {"state": 2, "routine": None}


def _make(
    tmp_path: Path, *, max_axis: float = 1.0, skills: BodySkills | None = None
) -> tuple[BridgeBodyPort, FakeClient]:
    clock = ManualClock(1_000_000_000_000)
    client = FakeClient()
    log = CommandLog(tmp_path / "commands.jsonl", clock)
    cfg = BrainConfig(body=BodyCfg(max_axis=max_axis))
    port = BridgeBodyPort(client, cfg, clock=clock, log=log, skills=skills)
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED, "s1")
    port.note_telemetry()
    port.note_battery()
    assert port.resume(OWNER)
    return port, client


@pytest.mark.asyncio
async def test_port_cap_1_0_sends_full_axis_and_refuses_over(tmp_path: Path) -> None:
    port, client = _make(tmp_path)
    assert port.axis_cap == 1.0
    ok = await port.drive(1.0, -1.0, 0.01, origin=OWNER, task_id="t1")
    assert ok.ok and client.drives == [(1.0, -1.0)]
    bad = await port.drive(1.2, 0.0, 0.01, origin=OWNER, task_id="t2")
    assert not bad.ok and bad.reason == gr.AXIS_OVER_CAP
    assert client.drives == [(1.0, -1.0)]  # nothing, not even a clamped 1.0, was sent


@pytest.mark.asyncio
async def test_port_policy_cap_from_info_lowers_the_cap(tmp_path: Path) -> None:
    port, client = _make(tmp_path)
    port.note_info({"policy_cap": 0.5})
    assert port.axis_cap == 0.5
    refused = await port.drive(0.8, 0.0, 0.01, origin=OWNER, task_id="t1")
    assert not refused.ok and refused.reason == gr.AXIS_OVER_CAP and client.drives == []
    allowed = await port.drive(0.5, 0.0, 0.01, origin=OWNER, task_id="t2")
    assert allowed.ok and client.drives == [(0.5, 0.0)]


@pytest.mark.asyncio
async def test_port_policy_cap_never_raises_the_config_cap(tmp_path: Path) -> None:
    port, client = _make(tmp_path, max_axis=0.4)
    port.note_info({"policy_cap": 1.0})
    assert port.axis_cap == 0.4
    res = await port.drive(0.6, 0.0, 0.01, origin=OWNER, task_id="t1")
    assert not res.ok and res.reason == gr.AXIS_OVER_CAP and client.drives == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [0.0, -0.5, 2.0, NAN])
async def test_port_unusable_policy_cap_refuses_all_motion(tmp_path: Path, cap: float) -> None:
    port, client = _make(tmp_path)
    port.note_info({"policy_cap": cap})
    res = await port.drive(0.1, 0.0, 0.01, origin=OWNER, task_id="t1")
    assert not res.ok and res.reason == gr.INVALID_CONFIG and client.drives == []


@pytest.mark.asyncio
async def test_port_non_finite_axis_sends_nothing(tmp_path: Path) -> None:
    port, client = _make(tmp_path)
    for ly, rx in ((NAN, 0.0), (0.0, INF), (-INF, 0.0)):
        res = await port.drive(ly, rx, 0.01, origin=OWNER, task_id="t1")
        assert not res.ok and res.reason == gr.AXIS_OVER_CAP
    assert client.drives == []


@pytest.mark.asyncio
async def test_skill_chunks_are_held_to_the_same_cap(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    box: dict[str, BridgeBodyPort] = {}

    async def turn(deg: float) -> None:
        try:
            await box["p"].skill_drive(0.0, 0.9, 0.05)
        except pt.BodyRefused as exc:
            seen["reason"] = exc.reason
            raise

    port, client = _make(tmp_path, skills=BodySkills(turn=turn))
    box["p"] = port
    port.set_calibrated(True)
    port.note_info({"policy_cap": 0.5})
    res = await port.turn_toward(10.0, origin=OWNER, task_id="t1")
    assert not res.ok and res.reason == pt.INVALID_CHUNK
    assert seen["reason"] == pt.INVALID_CHUNK and client.drives == []


@pytest.mark.asyncio
async def test_skill_drive_outside_a_skill_is_refused(tmp_path: Path) -> None:
    port, client = _make(tmp_path)
    with pytest.raises(pt.BodyRefused) as ei:
        await port.skill_drive(0.1, 0.0, 0.05)
    assert ei.value.reason == pt.NOT_IN_SKILL and client.drives == []


def test_no_move_or_distance_message_is_referenced_in_the_body_sources() -> None:
    """No timed-move message is used: only DRIVE setpoints exist in the core body path."""
    for mod in (gr, pt):
        src = inspect.getsource(mod)
        code = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", '"""'))]
        text = "\n".join(code).lower()
        assert "/move" not in text
        assert "move_distance" not in text and "timed_move" not in text
