"""Mutation-kill tests for src/aibrain/core/governor.py.

Each test pins one behaviour the module must have: exact boundaries of the windows, exact event and
log content, shedder bookkeeping, and the state file. Inputs are PressureSample sequences ticked
every 5 s on a ManualClock, as the supervisor sampler makes them.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import pytest

from aibrain.core.bus import Bus
from aibrain.core.clock import ManualClock
from aibrain.core.events import Announce, GovernorLevelChanged, ThermalChanged
from aibrain.core.governor import (
    DEFAULT_DISRUPTION_S,
    TOPIC_ANNOUNCE,
    TOPIC_GOVERNOR,
    TOPIC_THERMAL,
    Governor,
    GovernorPolicy,
    Level,
    ShedBook,
    ShedStat,
    Transition,
)
from aibrain.core.pressure import PressureSample, Thermal, UsageState

TICK = 5.0
START_NS = 1_000_000_000_000
LOGGER = "aibrain.core.governor"


class RecBus(Bus):
    def __init__(self, clock: ManualClock) -> None:
        super().__init__(clock)
        self.log: list[tuple[str, Any]] = []

    def publish(self, topic: str, event: Any) -> None:
        self.log.append((topic, event))
        super().publish(topic, event)

    def of(self, topic: str) -> list[Any]:
        return [e for t, e in self.log if t == topic]


class Shed:
    """A shedder that frees `mb` of the shared RSS figure; optionally has no min_level at all."""

    def __init__(
        self,
        name: str,
        mem: dict[str, float],
        *,
        min_level: int | None = 1,
        mb: float = 100.0,
        clock: ManualClock | None = None,
        restore_cost_s: float = 0.0,
        fail_restore: bool = False,
    ) -> None:
        self.name = name
        if min_level is not None:
            self.min_level = min_level
        self._mem = mem
        self._mb = mb
        self._clock = clock
        self._cost = restore_cost_s
        self._fail_restore = fail_restore
        self.shed_calls = 0
        self.restore_calls = 0

    @property
    def est_mb(self) -> float:
        return 0.0

    def shed(self) -> None:
        self.shed_calls += 1
        self._mem["rss"] -= self._mb

    def restore(self) -> None:
        if self._fail_restore:
            raise RuntimeError("restore failed")
        self.restore_calls += 1
        if self._clock is not None:
            self._clock.advance(self._cost)
        self._mem["rss"] += self._mb


class Rig:
    def __init__(
        self,
        policy: GovernorPolicy | None = None,
        *,
        bus: bool = False,
        book: ShedBook | None = None,
    ) -> None:
        self.clock = ManualClock(start_ns=START_NS)
        self.bus = RecBus(self.clock) if bus else None
        self.mem: dict[str, float] = {"rss": 4000.0}
        self.gov = Governor(
            self.clock, policy, bus=self.bus, rss_probe=lambda: self.mem["rss"], book=book
        )
        self.s = PressureSample()
        self.gov.observe(self.s)  # the baseline sample at t = 0

    @property
    def now_s(self) -> float:
        return (self.clock.monotonic_ns() - START_NS) / 1e9

    def step(self, dt: float = TICK, **chg: Any) -> Transition | None:
        self.clock.advance(dt)
        self.s = dataclasses.replace(self.s, **chg)
        return self.gov.observe(self.s)

    def run(
        self, seconds: float, *, po_per_min: float = 0.0, so_per_min: float = 0.0, **fixed: Any
    ) -> list[tuple[float, Transition]]:
        out: list[tuple[float, Transition]] = []
        for _ in range(round(seconds / TICK)):
            chg = dict(fixed)
            chg.setdefault("pageouts", self.s.pageouts + round(po_per_min * TICK / 60))
            chg.setdefault("swapouts", self.s.swapouts + round(so_per_min * TICK / 60))
            tr = self.step(**chg)
            if tr is not None:
                out.append((self.now_s, tr))
        return out

    def last_signals(self) -> Any:
        return self.gov._last_sig  # pyright: ignore[reportPrivateUsage]


def _msgs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


# ---- ShedBook: load -------------------------------------------------------------------------


def test_load_without_a_path_or_a_file_is_silent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    nopath = ShedBook(None)
    nopath.load()
    assert nopath.stats == {}
    missing = ShedBook(tmp_path / "absent.json")
    missing.load()
    assert missing.stats == {}
    assert _msgs(caplog) == [], "a missing file is the normal first start, not a warning"


def test_load_reads_every_field_and_defaults_sheds_to_zero(tmp_path: Path) -> None:
    path = tmp_path / "shedders.json"
    path.write_text(
        json.dumps(
            {
                "a": {"est_mb": 1.5, "disruption_s": 2.5, "sheds": 3},
                "b": {"est_mb": 4.0, "disruption_s": 0.5},
            }
        ),
        encoding="utf-8",
    )
    book = ShedBook(path)
    book.load()
    assert book.stats == {
        "a": ShedStat(est_mb=1.5, disruption_s=2.5, sheds=3),
        "b": ShedStat(est_mb=4.0, disruption_s=0.5, sheds=0),
    }


def test_load_reads_the_file_as_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "shedders.json"
    path.write_text(json.dumps({"a": {"est_mb": 1.0, "disruption_s": 1.0}}), encoding="utf-8")
    seen: list[Any] = []
    real = Path.read_text

    def spy(self: Path, *args: Any, **kwargs: Any) -> str:
        seen.append(kwargs.get("encoding", args[0] if args else None))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    book = ShedBook(path)
    book.load()
    assert [str(e).lower() for e in seen] == ["utf-8"]
    assert "a" in book.stats


def test_unreadable_file_warns_with_the_reason_and_starts_from_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "shedders.json"
    path.write_text("{not json", encoding="utf-8")
    caplog.set_level(logging.WARNING, logger=LOGGER)
    book = ShedBook(path)
    book.stats["x"] = ShedStat()
    book.load()
    assert book.stats == {}
    [msg] = _msgs(caplog)
    assert msg.startswith("shedders.json unreadable, starting from defaults: ")
    assert "Expecting" in msg, "the parser's reason is part of the message"


# ---- ShedBook: record and score -------------------------------------------------------------


def test_record_shed_counts_each_shed_and_keeps_the_last_measurement() -> None:
    book = ShedBook()
    book.record_shed("a", 100.0)
    book.record_shed("a", 40.0)
    assert book.stats["a"] == ShedStat(est_mb=40.0, disruption_s=DEFAULT_DISRUPTION_S, sheds=2)


def test_record_disruption_creates_an_unseen_shedder_with_defaults() -> None:
    book = ShedBook()
    book.record_disruption("new", 2.0)
    assert book.stats["new"] == ShedStat(est_mb=0.0, disruption_s=2.0, sheds=0)
    book.record_disruption("new", 0.001)
    assert book.stats["new"].disruption_s == 0.05, "floored at MIN_DISRUPTION_S"


def test_score_of_an_unmeasured_shedder_is_exactly_zero() -> None:
    book = ShedBook()
    assert book.score("never-seen") == 0.0
    book.record_shed("a", 50.0)
    assert book.score("a") == pytest.approx(50.0)


# ---- state files (ShedBook.save, Governor.write_state) --------------------------------------


def test_save_creates_missing_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "one" / "two" / "shedders.json"
    book = ShedBook(path)
    book.record_shed("a", 1.0)
    book.save()
    assert json.loads(path.read_text(encoding="utf-8"))["a"]["est_mb"] == 1.0


def test_save_writes_keys_in_sorted_order(tmp_path: Path) -> None:
    path = tmp_path / "shedders.json"
    book = ShedBook(path)
    book.record_shed("b", 1.0)
    book.record_shed("a", 2.0)
    book.save()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == ["a", "b"]
    assert list(data["a"]) == sorted(data["a"])


def test_save_writes_a_temp_file_beside_the_target_then_renames_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state" / "shedders.json"
    sources: list[Path] = []
    real_replace = os.replace

    def spy(src: Any, dst: Any) -> None:
        sources.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    book = ShedBook(target)
    book.record_shed("a", 1.0)
    book.save()
    [tmp] = sources
    assert tmp.parent == target.parent, "same directory: the rename is atomic"
    assert tmp.name.startswith("shedders.json."), "named after the target"
    assert tmp != target


def test_failed_save_removes_its_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "shedders.json"

    def boom(src: Any, dst: Any) -> None:
        raise RuntimeError("rename failed")

    monkeypatch.setattr(os, "replace", boom)
    book = ShedBook(target)
    book.record_shed("a", 1.0)
    with pytest.raises(RuntimeError, match="rename failed"):
        book.save()
    assert list(tmp_path.iterdir()) == []


def test_failed_save_reports_the_original_error_even_if_cleanup_also_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "shedders.json"

    def boom(src: Any, dst: Any) -> None:
        raise RuntimeError("rename failed")

    def no_unlink(path: Any) -> None:
        raise PermissionError("cannot unlink")

    monkeypatch.setattr(os, "replace", boom)
    monkeypatch.setattr(os, "unlink", no_unlink)
    book = ShedBook(target)
    book.record_shed("a", 1.0)
    with pytest.raises(RuntimeError, match="rename failed"):
        book.save()


def test_a_save_failure_is_logged_and_never_stops_the_governor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory", encoding="utf-8")
    rig = Rig(book=ShedBook(blocker / "shedders.json"))
    shed = Shed("a", rig.mem)
    rig.gov.register(shed)
    caplog.set_level(logging.WARNING, logger=LOGGER)
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.level == Level.L1
    assert rig.gov.shed_names == ("a",)
    [msg] = [m for m in _msgs(caplog) if m.startswith("could not write shedders.json: ")]
    assert not msg.endswith("None") and "Errno" in msg, "the OSError text is in the message"


# ---- initial state --------------------------------------------------------------------------


def test_a_fresh_governor_holds_no_free_memory_band() -> None:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock)
    gov.observe(PressureSample(free_mb=1700.0))  # above l1 (1600): no signal from a cold start
    assert gov._last_sig.free1 == ()  # pyright: ignore[reportPrivateUsage]


def test_an_unknown_free_figure_drops_the_held_band() -> None:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock)
    gov.observe(PressureSample(free_mb=500.0))
    assert gov._last_sig.sig3 == ("free_l3",)  # pyright: ignore[reportPrivateUsage]
    clock.advance(TICK)
    gov.observe(PressureSample(free_mb=None))  # sampler could not read it
    clock.advance(TICK)
    gov.observe(PressureSample(free_mb=1700.0))  # inside the old band's release margin
    sig = gov._last_sig  # pyright: ignore[reportPrivateUsage]
    assert sig.free1 == () and sig.sig2 == () and sig.sig3 == ()


# ---- shedder lookups ------------------------------------------------------------------------


def test_a_shedder_without_min_level_sheds_at_l1() -> None:
    rig = Rig()
    plain = Shed("plain", rig.mem, min_level=None)
    assert not hasattr(plain, "min_level")
    rig.gov.register(plain)
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.level == Level.L1
    assert rig.gov.shed_names == ("plain",)
    assert plain.shed_calls == 1


# ---- the tick: logging, clocks, window boundaries -------------------------------------------


def test_pressure_2_is_logged_on_the_first_sample_with_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    caplog.set_level(logging.INFO, logger=LOGGER)
    rig.step(pressure_level=2)
    assert _msgs(caplog) == ["memory pressure level 2 seen: expected in engaged use, no action"]
    rig.step(pressure_level=2)
    assert len(_msgs(caplog)) == 1
    assert rig.gov.pressure2_samples == 2


def test_level_since_is_kept_while_the_level_holds_and_restarts_on_a_change() -> None:
    rig = Rig()
    rig.run(100, pressure_level=2)
    assert rig.gov.snapshot()["since_s"] == pytest.approx(100.0), "L0 since construction"
    rig2 = Rig()
    rig2.run(95, usage=UsageState.AMBER)  # L1 from t = 65
    assert rig2.gov.level == Level.L1
    assert rig2.gov.snapshot()["since_s"] == pytest.approx(30.0)


def test_persistence_clock_starts_on_the_tick_the_level_rises() -> None:
    rig = Rig()
    trs = rig.run(130, usage=UsageState.AMBER)
    assert [(t, tr.new) for t, tr in trs] == [(65.0, Level.L1), (125.0, Level.L2)]


def test_snapshot_has_exactly_the_documented_keys() -> None:
    rig = Rig()
    rig.run(20, pressure_level=2)
    snap = rig.gov.snapshot()
    assert set(snap) == {
        "level",
        "since_s",
        "reasons",
        "thermal",
        "pressure2_samples",
        "shed",
        "capabilities",
    }
    assert snap["pressure2_samples"] == 4
    assert snap["since_s"] == pytest.approx(20.0)


def test_fall_resets_the_level_clock() -> None:
    rig = Rig()
    rig.run(70, usage=UsageState.AMBER)
    trs = rig.run(150, usage=UsageState.GREEN)
    [(t_fall, tr)] = trs
    assert tr.new == Level.L0
    assert rig.gov.snapshot()["since_s"] == pytest.approx(rig.now_s - t_fall)


def test_history_keeps_the_entry_exactly_one_window_old() -> None:
    # the oldest entry is exactly 600 s old at t = 600: still inside the compressor window
    rig = Rig()
    rig.run(600, compressor_mb=700.0)
    assert rig.now_s == 600.0
    assert "compressor_growth" in rig.last_signals().own1
    rig.step(compressor_mb=700.0)  # t = 605: the baseline is now 605 s old, the next one is 600 s
    assert "compressor_growth" not in rig.last_signals().own1


@pytest.mark.parametrize(("growth_mb", "fires"), [(500.0, False), (501.0, True)])
def test_swap_growth_is_strictly_over_500_mb_per_hour_at_a_3600_s_span(
    growth_mb: float, fires: bool
) -> None:
    rig = Rig()
    rig.run(3595)  # flat swap; the baseline stays exactly 3600 s old at the next tick
    rig.step(swap_used_mb=growth_mb)
    assert rig.now_s == 3600.0
    assert ("swap_growth" in rig.last_signals().sig3) is fires


def test_swap_growth_needs_a_span_of_exactly_600_s() -> None:
    rig = Rig()
    rig.run(595)
    assert "swap_growth" not in rig.last_signals().sig3
    rig.step(swap_used_mb=600.0)  # span 600 s, 3600 MB/h
    assert rig.now_s == 600.0
    assert "swap_growth" in rig.last_signals().sig3


def test_oldest_within_a_window_nobody_reaches_answers_the_newest_entry() -> None:
    rig = Rig()
    rig.run(10)
    now = rig.clock.monotonic_ns()
    t, sample = rig.gov._oldest_within(now, -1.0)  # pyright: ignore[reportPrivateUsage]
    assert t == now and sample is rig.s


def test_rate_is_zero_below_the_minimum_span_and_computed_at_exactly_it() -> None:
    rig = Rig()
    rig.step(1.0, pageouts=1000)
    now = rig.clock.monotonic_ns()
    assert rig.gov._rate_per_min(now, rig.s, "pageouts") == 0.0  # pyright: ignore[reportPrivateUsage]
    rig2 = Rig()
    rig2.step(4.0, pageouts=1000)  # span == rate_min_span_s
    now2 = rig2.clock.monotonic_ns()
    assert rig2.gov._rate_per_min(now2, rig2.s, "pageouts") == 15000.0  # pyright: ignore[reportPrivateUsage]
    assert "pageout_rate" in rig2.last_signals().own1


# ---- signal names ---------------------------------------------------------------------------


def test_swapout_signal_is_named_swapout_rate() -> None:
    rig = Rig()
    rig.run(70, so_per_min=6000.0)
    assert [t.reasons for t in rig.gov.transitions] == [("swapout_rate",)]


def test_compressor_signal_is_named_compressor_growth() -> None:
    rig = Rig()
    rig.run(70, compressor_mb=700.0)
    assert [t.reasons for t in rig.gov.transitions] == [("compressor_growth",)]


def test_battery_signal_is_named_on_battery_and_leans_to_l2() -> None:
    rig = Rig()
    rig.run(70, on_battery_s=700.0)
    assert [(t.new, t.reasons) for t in rig.gov.transitions] == [(Level.L2, ("on_battery",))]


# ---- thermal and level events ---------------------------------------------------------------

_HEX32 = re.compile(r"^[0-9a-f]{32}$")


def test_thermal_change_is_logged_and_published_with_time_and_trace_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None
    caplog.set_level(logging.INFO, logger=LOGGER)
    rig.step(thermal=Thermal.SERIOUS)
    assert "thermal state SERIOUS" in _msgs(caplog)
    [ev] = rig.bus.of(TOPIC_THERMAL)
    assert isinstance(ev, ThermalChanged) and ev.level == "SERIOUS"
    assert ev.ts_ns == rig.clock.time_ns()
    assert _HEX32.match(ev.trace_id)


def test_level_and_announce_events_carry_time_and_a_fresh_trace_id() -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None
    rig.run(70, usage=UsageState.AMBER)
    t_rise = START_NS + 65_000_000_000  # the tick on which L1 is reached
    [lvl] = rig.bus.of(TOPIC_GOVERNOR)
    [ann] = rig.bus.of(TOPIC_ANNOUNCE)
    assert isinstance(lvl, GovernorLevelChanged) and isinstance(ann, Announce)
    assert lvl.ts_ns == t_rise and ann.ts_ns == t_rise
    assert _HEX32.match(lvl.trace_id) and _HEX32.match(ann.trace_id)
    assert lvl.trace_id != ann.trace_id
    assert ann.args == {"level": "L1"} and ann.text_key == "governor.l1"


def test_announce_repeat_window_is_exactly_one_hour_from_the_last_announcement() -> None:
    rig = Rig(bus=True)
    bus = rig.bus
    assert bus is not None

    def l1_announcements() -> int:
        return sum(1 for e in bus.of(TOPIC_ANNOUNCE) if e.text_key == "governor.l1")

    def blip_ending_at(rise_s: float) -> None:
        rig.run(rise_s - 65 - rig.now_s, usage=UsageState.GREEN)  # idle (L0) until the AMBER start
        rig.run(65, usage=UsageState.AMBER)
        assert rig.now_s == rise_s and rig.gov.level == Level.L1
        rig.run(140, usage=UsageState.GREEN)  # clear for 120 s: back to L0
        assert rig.gov.level == Level.L0

    blip_ending_at(65.0)
    assert l1_announcements() == 1
    blip_ending_at(2000.0)  # 1935 s after the first: inside the hour, silent
    assert l1_announcements() == 1
    blip_ending_at(3665.0)  # exactly 3600 s after the first: allowed again
    assert l1_announcements() == 2


# ---- transitions ----------------------------------------------------------------------------


def test_transition_fields_on_a_jump_to_l3_and_on_the_fall_that_restores() -> None:
    book = ShedBook()
    book.record_shed("b", 500.0)  # b is measured better than a, so b is shed first
    book.record_shed("a", 10.0)
    rig = Rig(book=book)
    a = Shed("a", rig.mem, min_level=1, mb=10.0)
    b = Shed("b", rig.mem, min_level=3, mb=500.0)
    rig.gov.register(a)
    rig.gov.register(b)
    up = rig.run(70, pressure_level=4, thermal=Thermal.SERIOUS)
    [(t_up, rise)] = up
    assert rise == Transition(
        START_NS + int(t_up * 1e9),
        Level.L0,
        Level.L3,
        ("pressure_4", "thermal_serious"),
        shed=("b", "a"),
        restored=(),
    )
    # pressure clears, thermal stays serious: L3 -> L2 only, no reason is attached to a fall,
    # a (min_level 1) stays shed and b (min_level 3) is restored although a sits after it
    down = rig.run(150, pressure_level=1, thermal=Thermal.SERIOUS)
    [(t_down, fall)] = down
    assert fall == Transition(
        START_NS + int(t_down * 1e9),
        Level.L3,
        Level.L2,
        (),
        shed=(),
        restored=("b",),
    )
    assert rig.gov.shed_names == ("a",)
    assert rig.gov.snapshot()["reasons"] == []
    assert (a.restore_calls, b.restore_calls) == (0, 1)


def test_transition_log_line_lists_reasons_shed_and_restored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    rig.gov.register(Shed("a", rig.mem))
    rig.gov.register(Shed("b", rig.mem))
    caplog.set_level(logging.INFO, logger=LOGGER)
    rig.run(70, usage=UsageState.AMBER, po_per_min=20000.0)
    rig.run(200, usage=UsageState.GREEN)
    lines = [m for m in _msgs(caplog) if m.startswith("governor ")]
    assert lines == [
        "governor L0 -> L1 reasons=pageout_rate,usage_amber shed=a,b restored=-",
        "governor L1 -> L0 reasons=clear shed=- restored=b,a",
    ]


def test_shedder_registered_after_its_level_was_crossed_waits_for_the_next_crossing() -> None:
    rig = Rig()
    rig.run(70, usage=UsageState.AMBER)  # L1 now
    late = Shed("late", rig.mem, min_level=1)
    rig.gov.register(late)
    rig.run(60, usage=UsageState.AMBER)  # L1 -> L2 by persistence: min_level 1 is not crossed again
    assert rig.gov.level == Level.L2
    assert late.shed_calls == 0 and rig.gov.shed_names == ()


def test_failed_shed_is_logged_with_the_shedder_name(caplog: pytest.LogCaptureFixture) -> None:
    rig = Rig()

    class Broken(Shed):
        def shed(self) -> None:
            raise RuntimeError("no")

    rig.gov.register(Broken("stt", rig.mem))
    caplog.set_level(logging.ERROR, logger=LOGGER)
    rig.run(70, usage=UsageState.AMBER)
    assert "shedder stt failed to shed" in _msgs(caplog)
    assert rig.gov.shed_names == ()


def test_failed_restore_is_logged_and_the_next_shedder_is_still_restored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    a = Shed("a", rig.mem)
    b = Shed("b", rig.mem, fail_restore=True)
    rig.gov.register(a)
    rig.gov.register(b)
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.shed_names == ("a", "b")
    caplog.set_level(logging.ERROR, logger=LOGGER)
    rig.run(200, usage=UsageState.GREEN)
    assert rig.gov.level == Level.L0
    assert "shedder b failed to restore" in _msgs(caplog)
    assert a.restore_calls == 1, "b is restored first (reverse order) and fails; a must still run"
    assert rig.gov.shed_names == ("b",), "only the failed one stays marked shed"
    assert rig.gov.transitions[-1].restored == ("a",)


@pytest.mark.parametrize(
    ("cost_s", "recorded"),
    [(0.0, DEFAULT_DISRUPTION_S), (0.5, 0.5), (3.0, 3.0)],
)
def test_restore_records_the_measured_disruption_only_when_time_passed(
    cost_s: float, recorded: float
) -> None:
    rig = Rig()
    rig.gov.register(Shed("a", rig.mem, clock=rig.clock, restore_cost_s=cost_s))
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.book.stats["a"].disruption_s == DEFAULT_DISRUPTION_S
    rig.run(200, usage=UsageState.GREEN)
    assert rig.gov.level == Level.L0
    assert rig.gov.book.stats["a"].disruption_s == pytest.approx(recorded)
