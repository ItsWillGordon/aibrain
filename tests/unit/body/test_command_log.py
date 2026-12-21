"""CommandLog: append-only, mode 0600, bounded window, no free text."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from aibrain.body import command_log as cl
from aibrain.body.command_log import CommandLog, clean_id
from aibrain.core.clock import ManualClock

pytestmark = pytest.mark.unit


def put(log: CommandLog, phase: str = cl.PHASE_DECISION, **kw: object) -> cl.CommandRecord:
    args: dict[str, object] = {
        "phase": phase,
        "kind": "drive",
        "origin": "owner_verified",
        "allowed": True,
        "reason": "ok",
    }
    args.update(kw)
    return log.append(**args)  # type: ignore[arg-type]


def test_lines_are_appended_never_rewritten(tmp_path: Path) -> None:
    clock = ManualClock(5_000_000_000)
    log = CommandLog(tmp_path / "logs" / "commands.jsonl", clock)
    put(log, task_id="t1", session_id="s1", expected_duration_s=0.5)
    assert log.path is not None
    first = log.path.read_bytes()
    clock.advance(1.0)
    put(log, cl.PHASE_START, task_id="t1", session_id="s1")
    second = log.path.read_bytes()
    assert second.startswith(first) and len(second) > len(first)
    lines = [json.loads(x) for x in second.decode().splitlines()]
    assert [x["seq"] for x in lines] == [1, 2]
    assert lines[0]["phase"] == "decision" and lines[1]["phase"] == "start"
    assert lines[0]["task_id"] == "t1" and lines[0]["session_id"] == "s1"
    assert lines[0]["expected_duration_s"] == 0.5
    assert lines[1]["ts_ns"] - lines[0]["ts_ns"] == 1_000_000_000
    log.close()


def test_file_mode_is_0600_even_if_it_existed_wider(tmp_path: Path) -> None:
    p = tmp_path / "c.jsonl"
    p.write_text("", encoding="utf-8")
    p.chmod(0o644)
    log = CommandLog(p, ManualClock())
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    log.close()


def test_existing_lines_survive_a_new_instance(tmp_path: Path) -> None:
    p = tmp_path / "c.jsonl"
    a = CommandLog(p, ManualClock())
    put(a)
    a.close()
    before = p.read_bytes()
    b = CommandLog(p, ManualClock())
    put(b)
    b.close()
    assert p.read_bytes().startswith(before)
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2


def test_sequence_is_monotonic_and_only_counts_written_lines(tmp_path: Path) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    assert [put(log).seq for _ in range(3)] == [1, 2, 3]
    log.close()
    with pytest.raises(OSError):
        put(log)  # closed: refused, and the number is not used up
    assert log.recent()[-1].seq == 3


def test_unknown_phase_rejected(tmp_path: Path) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    with pytest.raises(ValueError):
        put(log, "rewrite")
    log.close()


@pytest.mark.parametrize("phase", list(cl.PHASES))
def test_every_phase_is_accepted(phase: str, tmp_path: Path) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    assert put(log, phase).phase == phase
    log.close()


def test_ids_are_cleaned_and_capped(tmp_path: Path) -> None:
    assert clean_id('a b\nc"d') == "a_b_c_d"
    assert clean_id("x" * 200) == "x" * 64
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    rec = put(log, task_id='evil\n{"x":1}', detail="free text here")
    assert "\n" not in rec.task_id and " " not in rec.detail
    assert len(log.path.read_text(encoding="utf-8").splitlines()) == 1  # type: ignore[union-attr]
    log.close()


def test_memory_window_is_bounded_but_file_keeps_everything(tmp_path: Path) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock(), memory=3)
    for _ in range(5):
        put(log)
    assert [r.seq for r in log.recent()] == [3, 4, 5]
    assert [r.seq for r in log.since(3)] == [4, 5]
    assert len(log.path.read_text(encoding="utf-8").splitlines()) == 5  # type: ignore[union-attr]
    log.close()
    with pytest.raises(ValueError):
        CommandLog(None, ManualClock(), memory=0)


def test_memory_only_log_without_a_path() -> None:
    log = CommandLog(None, ManualClock())
    assert put(log).seq == 1 and log.path is None
    log.close()


def test_nan_is_never_written(tmp_path: Path) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    with pytest.raises(ValueError):
        put(log, ly=float("nan"))
    assert (tmp_path / "c.jsonl").read_bytes() == b""
    log.close()


def test_short_write_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = CommandLog(tmp_path / "c.jsonl", ManualClock())
    monkeypatch.setattr(os, "write", lambda fd, data: 1)
    with pytest.raises(OSError):
        put(log)
    assert log.recent() == ()
    log.close()


# ---- commanded_at: what the unexpected-motion monitor asks ----------


def _ns(s: float) -> int:
    return round(s * 1e9)


def test_commanded_window_follows_start_and_end() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, task_id="t1", session_id="s", expected_duration_s=2.0)
    assert not log.commanded_at(_ns(8.9))
    assert log.commanded_at(_ns(9.0))  # start - 1 s lead
    assert log.commanded_at(_ns(10.0))
    assert log.commanded_at(_ns(16.9))  # no END yet: start + expected + settle 5 s
    assert not log.commanded_at(_ns(17.1))
    clock.advance(1.0)
    put(log, cl.PHASE_END, task_id="t1", session_id="s", ok=True)
    assert log.commanded_at(_ns(11.5))
    assert log.commanded_at(_ns(12.5))  # ended at 11.0; the window runs to start + 2 + 5 s
    assert not log.commanded_at(_ns(17.1))


def test_motion_observed_just_before_start_is_commanded() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, task_id="t1", session_id="s", expected_duration_s=1.0)
    assert log.commanded_at(_ns(9.2))  # 800 ms before the START stamp
    assert not log.commanded_at(_ns(8.9))


def test_a_lost_end_keeps_the_window_open_for_the_whole_command() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, kind="turn", task_id="t1", session_id="s", expected_duration_s=4.5)
    assert log.commanded_at(_ns(14.4))  # still turning, END never written
    assert log.commanded_at(_ns(19.4))  # settle 5 s
    assert not log.commanded_at(_ns(19.6))


def test_a_reused_task_id_does_not_hide_the_first_command() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, task_id="t", session_id="s", expected_duration_s=1.0)
    clock.advance(1.0)
    put(log, cl.PHASE_END, task_id="t", session_id="s", ok=True)
    clock.advance(30.0)
    put(log, cl.PHASE_START, task_id="t", session_id="s", expected_duration_s=1.0)
    clock.advance(1.0)
    put(log, cl.PHASE_END, task_id="t", session_id="s", ok=True)
    assert log.commanded_at(_ns(10.5))  # inside the first command
    assert log.commanded_at(_ns(41.5))  # inside the second
    assert not log.commanded_at(_ns(25.0))  # between them
    assert not log.commanded_at(_ns(47.5))  # after the second, past start + expected + settle


def test_refused_decision_is_not_a_command() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    put(log, cl.PHASE_DECISION, allowed=False, reason="halted", task_id="t1")
    put(log, cl.PHASE_START, allowed=False, reason="halted", task_id="t1", expected_duration_s=5.0)
    assert not log.commanded_at(0)


def test_different_tasks_do_not_extend_each_other() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    put(log, cl.PHASE_START, task_id="a", expected_duration_s=1.0)
    clock.advance(0.5)
    put(log, cl.PHASE_END, task_id="a", ok=True)
    clock.advance(10.0)
    put(log, cl.PHASE_START, task_id="b", expected_duration_s=1.0)
    assert log.commanded_at(_ns(10.6))
    assert not log.commanded_at(_ns(7.0))  # between a (to 6.0) and b (from 9.5)


# ---- the window stays open to start + expected + settle ----------


def test_an_end_written_at_the_ack_keeps_the_window_for_the_robots_own_routine() -> None:
    """port.dock() writes END when client.dock() returns the ACK; the robot then drives to the dock
    for tens of seconds (that trace must raise zero alerts)."""
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, kind="dock", task_id="d", session_id="s", expected_duration_s=120.0)
    clock.advance(0.2)
    put(log, cl.PHASE_END, kind="dock", task_id="d", session_id="s", ok=True)
    assert log.commanded_at(_ns(30.2))  # 20 s after the ACK: still the commanded dock
    assert log.commanded_at(_ns(134.9))  # start + expected + settle
    assert not log.commanded_at(_ns(135.1))


def test_the_window_closes_at_the_later_of_end_grace_and_start_expected_settle() -> None:
    clock = ManualClock(0)
    log = CommandLog(None, clock)
    clock.advance(10.0)
    put(log, cl.PHASE_START, task_id="t1", session_id="s", expected_duration_s=1.0)
    clock.advance(9.0)  # a command that overran its expected length
    put(log, cl.PHASE_END, task_id="t1", session_id="s", ok=True)
    assert log.commanded_at(_ns(19.9))  # end + grace 1 s is later than start + 1 + 5
    assert not log.commanded_at(_ns(20.1))
