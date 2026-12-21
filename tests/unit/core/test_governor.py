"""Core governor: levels, hysteresis, shedders, capabilities, events.

Inputs are PressureSample sequences of the shape the real source produces: cumulative page
counters that only grow (except across a reboot), a compressor size, a swap size, pressure level
1/2/4. Time is a ManualClock ticked every 5 s like the supervisor sampler.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aibrain.core.bus import Bus
from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.events import Announce, GovernorLevelChanged, ThermalChanged
from aibrain.core.governor import (
    TOPIC_ANNOUNCE,
    TOPIC_GOVERNOR,
    TOPIC_THERMAL,
    Capabilities,
    Governor,
    GovernorPolicy,
    Level,
    ShedBook,
    ShedStat,
    Transition,
    WorkerKind,
    capabilities,
    thermal_actions,
)
from aibrain.core.pressure import PressureSample, Thermal, UsageState

TICK = 5.0
START_NS = 1_000_000_000_000


class RecBus(Bus):
    """A Bus that also records every publish, in order."""

    def __init__(self, clock: ManualClock) -> None:
        super().__init__(clock)
        self.log: list[tuple[str, Any]] = []

    def publish(self, topic: str, event: Any) -> None:
        self.log.append((topic, event))
        super().publish(topic, event)

    def of(self, topic: str) -> list[Any]:
        return [e for t, e in self.log if t == topic]


class FakeShedder:
    def __init__(
        self,
        name: str,
        mem: dict[str, float],
        *,
        min_level: int = 1,
        mb: float = 100.0,
        events: list[str] | None = None,
        clock: ManualClock | None = None,
        restore_cost_s: float = 0.0,
        fail_shed: bool = False,
        fail_restore: bool = False,
    ) -> None:
        self.name = name
        self.min_level = min_level
        self._mem = mem
        self._mb = mb
        self._events = events if events is not None else []
        self._clock = clock
        self._cost = restore_cost_s
        self._fail_shed = fail_shed
        self._fail_restore = fail_restore

    @property
    def est_mb(self) -> float:
        return 0.0

    def shed(self) -> None:
        if self._fail_shed:
            raise RuntimeError("shed failed")
        self._events.append("shed:" + self.name)
        self._mem["rss"] -= self._mb

    def restore(self) -> None:
        if self._fail_restore:
            raise RuntimeError("restore failed")
        if self._clock is not None:
            self._clock.advance(self._cost)
        self._events.append("restore:" + self.name)
        self._mem["rss"] += self._mb


class Rig:
    def __init__(
        self,
        policy: GovernorPolicy | None = None,
        *,
        bus: bool = False,
        book: ShedBook | None = None,
        mem: dict[str, float] | None = None,
        initial: PressureSample | None = None,
    ) -> None:
        self.clock = ManualClock(start_ns=START_NS)
        self.bus = RecBus(self.clock) if bus else None
        self.mem = mem if mem is not None else {"rss": 4000.0}
        self.gov = Governor(
            self.clock,
            policy,
            bus=self.bus,
            rss_probe=lambda: self.mem["rss"],
            book=book,
        )
        self.s = initial or PressureSample()
        self.gov.observe(self.s)  # the baseline sample at t = 0

    @property
    def now_s(self) -> float:
        return (self.clock.monotonic_ns() - START_NS) / 1e9

    def step(self, dt: float = TICK, **chg: Any) -> Transition | None:
        self.clock.advance(dt)
        self.s = dataclasses.replace(self.s, **chg)
        return self.gov.observe(self.s)

    def run(
        self,
        seconds: float,
        *,
        po_per_min: float = 0.0,
        so_per_min: float = 0.0,
        swap_mb_per_h: float = 0.0,
        **fixed: Any,
    ) -> list[tuple[float, Transition]]:
        """Tick for `seconds`; counters grow at the given rates. Returns (elapsed_s, transition)."""
        out: list[tuple[float, Transition]] = []
        for _ in range(round(seconds / TICK)):
            chg = dict(fixed)
            chg.setdefault("pageouts", self.s.pageouts + round(po_per_min * TICK / 60))
            chg.setdefault("swapouts", self.s.swapouts + round(so_per_min * TICK / 60))
            chg.setdefault("swap_used_mb", self.s.swap_used_mb + swap_mb_per_h * TICK / 3600)
            tr = self.step(**chg)
            if tr is not None:
                out.append((self.now_s, tr))
        return out

    def reach(self, level: Level) -> None:
        """Drive to `level` with the signal that defines it."""
        sig = {
            Level.L1: {"usage": UsageState.AMBER},
            Level.L2: {"thermal": Thermal.SERIOUS},
            Level.L3: {"pressure_level": 4},
        }[level]
        self.run(70, **sig)
        assert self.gov.level == level


def levels(trs: list[tuple[float, Transition]]) -> list[Level]:
    return [t.new for _, t in trs]


# ---- pressure level 2 alone, boundaries ------------------------------------------------------


def test_pressure_2_alone_never_triggers_and_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    with caplog.at_level(logging.INFO, logger="aibrain.core.governor"):
        trs = rig.run(1000, pressure_level=2)
    assert trs == [] and rig.gov.level == Level.L0
    assert rig.gov.pressure2_samples == 200
    assert sum("level 2 seen" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize(
    "pressure,expected", [(1, Level.L0), (2, Level.L0), (4, Level.L3)]
)  # every value kern.memorystatus_vm_pressure_level can take
def test_every_pressure_level_value(pressure: int, expected: Level) -> None:
    rig = Rig()
    rig.run(120, pressure_level=pressure)
    assert rig.gov.level == expected


@pytest.mark.parametrize("rate", [0, 4800, 4980])  # whole pages per 5 s tick: 0, 400, 415
def test_pageout_rate_below_threshold_is_quiet(rate: int) -> None:
    rig = Rig()
    assert rig.run(600, po_per_min=rate) == []


@pytest.mark.parametrize("rate", [0, 960, 996])  # 0, 80, 83 pages per tick
def test_swapout_rate_below_threshold_is_quiet(rate: int) -> None:
    rig = Rig()
    assert rig.run(600, so_per_min=rate) == []


def test_rate_exactly_at_the_threshold_is_quiet_and_just_over_triggers() -> None:
    policy = GovernorPolicy(pageout_pages_per_min=4980.0, swapout_pages_per_min=996.0)
    assert Rig(policy).run(600, po_per_min=4980) == []
    assert Rig(policy).run(600, so_per_min=996) == []
    assert levels(Rig(policy).run(70, po_per_min=5040)) == [Level.L1]
    assert levels(Rig(policy).run(70, so_per_min=1020)) == [Level.L1]


def test_compressor_growth_at_threshold_is_quiet() -> None:
    rig = Rig()
    assert rig.run(900, compressor_mb=600.0) == []


# ---- L1 -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"po_per_min": 6000},
        {"so_per_min": 1500},
        {"compressor_mb": 601.0},
        {"usage": UsageState.AMBER},
    ],
)
def test_each_l1_signal_alone_reaches_l1_after_60_s(kwargs: dict[str, Any]) -> None:
    rig = Rig()
    first = rig.run(55, **kwargs)
    assert first == [] and rig.gov.level == Level.L0, "not before the signal has held 60 s"
    trs = rig.run(10, **kwargs)
    assert levels(trs) == [Level.L1]
    assert 60 <= trs[0][0] - 5 <= 65, "signal began at t=5; level change 60 to 65 s later"
    assert rig.gov.level == Level.L1


def test_l1_reasons_name_the_signal() -> None:
    rig = Rig()
    trs = rig.run(70, po_per_min=6000, usage=UsageState.AMBER)
    assert set(trs[0][1].reasons) == {"pageout_rate", "usage_amber"}


def test_l1_signal_that_stops_before_60_s_never_raises_and_the_clock_restarts() -> None:
    rig = Rig()
    assert rig.run(50, usage=UsageState.AMBER) == []
    assert rig.run(10, usage=UsageState.GREEN) == []
    assert rig.run(50, usage=UsageState.AMBER) == []  # 50 s again, not 100 s
    assert rig.gov.level == Level.L0


def test_compressor_growth_window_expires_then_level_falls() -> None:
    rig = Rig()
    trs = rig.run(1000, compressor_mb=601.0)
    # the growth also persists despite L1, so it goes lean first, then back down one level at a time
    assert levels(trs) == [Level.L1, Level.L2, Level.L1, Level.L0]
    assert trs[2][0] - 600 >= 120, "growth leaves the 10 min window at t=600, then 120 s clear"


# ---- L2 -------------------------------------------------------------------------------------


def test_l1_signals_persisting_60_s_despite_l1_reach_l2() -> None:
    rig = Rig()
    trs = rig.run(200, usage=UsageState.AMBER)
    assert levels(trs) == [Level.L1, Level.L2]
    gap = trs[1][0] - trs[0][0]
    assert 60 <= gap <= 65, "L2 comes 60 s after L1 was entered"
    assert "usage_amber" in trs[1][1].reasons


def test_thermal_serious_goes_straight_to_l2() -> None:
    rig = Rig()
    trs = rig.run(70, thermal=Thermal.SERIOUS)
    assert [(t.old, t.new) for _, t in trs] == [(Level.L0, Level.L2)]
    assert "thermal_serious" in trs[0][1].reasons


def test_thermal_fair_changes_no_level() -> None:
    rig = Rig()
    assert rig.run(900, thermal=Thermal.FAIR) == []
    assert thermal_actions(rig.gov.thermal).stop_batch


@pytest.mark.parametrize("seconds,expected", [(600, Level.L0), (601, Level.L2)])
def test_mac_on_battery_over_ten_minutes_is_lean(seconds: int, expected: Level) -> None:
    rig = Rig()
    rig.run(70, on_battery_s=float(seconds))
    assert rig.gov.level == expected


# ---- L3 -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"pressure_level": 4}, "pressure_4"),
        ({"rss_over_budget": True}, "rss_over_budget"),
        ({"usage": UsageState.RED}, "usage_red"),
        ({"thermal": Thermal.CRITICAL}, "thermal_critical"),
    ],
)
def test_each_l3_signal_alone_reaches_l3_after_60_s(kwargs: dict[str, Any], reason: str) -> None:
    rig = Rig()
    assert rig.run(55, **kwargs) == []
    trs = rig.run(15, **kwargs)
    assert [(t.old, t.new) for _, t in trs] == [(Level.L0, Level.L3)]
    assert reason in trs[0][1].reasons


def test_swap_growth_over_500_mb_per_hour_reaches_l3_only_after_a_10_minute_span() -> None:
    rig = Rig()
    assert rig.run(595, swap_mb_per_h=1200) == [], "span under 10 min is not judged"
    trs = rig.run(120, swap_mb_per_h=1200)
    assert levels(trs) == [Level.L3]
    assert "swap_growth" in trs[0][1].reasons


def test_slow_swap_growth_is_quiet() -> None:
    rig = Rig()
    assert rig.run(3000, swap_mb_per_h=400) == []


def test_flat_swap_however_large_is_quiet() -> None:
    rig = Rig(initial=PressureSample(swap_used_mb=1900.0))
    assert rig.run(1500, swap_used_mb=1900.0) == []


# ---- hysteresis -----------------------------------------------------------------------------


def test_down_is_one_level_per_120_s_of_clear_signals() -> None:
    rig = Rig()
    rig.reach(Level.L3)
    trs = rig.run(500, pressure_level=1)
    assert levels(trs) == [Level.L2, Level.L1, Level.L0]
    gaps = [trs[i + 1][0] - trs[i][0] for i in range(len(trs) - 1)]
    first_clear = trs[0][0]
    assert 120 <= first_clear - 70 <= 130, "first step down 120 s after the signal cleared"
    assert all(120 <= g <= 130 for g in gaps)


def test_clear_streak_broken_by_a_signal_restarts_the_120_s() -> None:
    rig = Rig()
    rig.reach(Level.L3)
    assert rig.run(100, pressure_level=1) == []
    assert rig.run(5, pressure_level=4) == []
    assert rig.run(100, pressure_level=1) == []
    assert rig.gov.level == Level.L3


def test_signal_gone_but_a_lower_condition_still_holds_stops_at_that_level() -> None:
    rig = Rig()
    rig.reach(Level.L3)
    trs = rig.run(1000, pressure_level=1, usage=UsageState.AMBER)
    assert levels(trs) == [Level.L2], "AMBER persisting at L2 keeps it lean; it never reaches L1"
    assert rig.gov.level == Level.L2


def test_signal_that_flaps_never_raises_the_level() -> None:
    rig = Rig()
    for _ in range(10):
        assert rig.run(55, pressure_level=4) == []
        assert rig.run(5, pressure_level=1) == []
    assert rig.gov.level == Level.L0


def test_one_two_four_one_script() -> None:
    rig = Rig()
    assert rig.run(300, pressure_level=1) == []
    assert rig.run(300, pressure_level=2) == []
    trs = rig.run(120, pressure_level=4)
    assert levels(trs) == [Level.L3]
    assert levels(rig.run(500, pressure_level=1)) == [Level.L2, Level.L1, Level.L0]


def test_counter_reset_across_a_reboot_does_not_blind_or_fake_a_signal() -> None:
    rig = Rig()
    assert rig.run(30, po_per_min=6000) == []
    assert rig.s.pageouts > 1000
    rig.step(pageouts=0, swapouts=0)  # reboot: counters restart
    trs = rig.run(70, po_per_min=6000)
    assert levels(trs) == [Level.L1], "signal judged from the new counters, not the old ones"
    assert trs[0][0] - 35 <= 65


# ---- worker admission and capabilities (every state) ----------------------------------------

ADMIT = {
    Level.L0: {WorkerKind.NORMAL: True, WorkerKind.OWNER_EXPLICIT: True, WorkerKind.SAFETY: True},
    Level.L1: {WorkerKind.NORMAL: True, WorkerKind.OWNER_EXPLICIT: True, WorkerKind.SAFETY: True},
    Level.L2: {WorkerKind.NORMAL: False, WorkerKind.OWNER_EXPLICIT: True, WorkerKind.SAFETY: True},
    Level.L3: {WorkerKind.NORMAL: False, WorkerKind.OWNER_EXPLICIT: False, WorkerKind.SAFETY: True},
}


@pytest.mark.parametrize("level", list(Level))
@pytest.mark.parametrize("kind", list(WorkerKind))
def test_admit_worker_every_level_and_kind(level: Level, kind: WorkerKind) -> None:
    rig = Rig()
    if level != Level.L0:
        rig.reach(level)
    assert rig.gov.level == level
    assert rig.gov.admit_worker(kind) is ADMIT[level][kind]


def test_capabilities_per_level_and_the_stop_path_is_never_degraded() -> None:
    assert capabilities(Level.L0) == Capabilities("any", True, False, False)
    assert capabilities(Level.L1) == Capabilities("any", True, False, False)
    assert capabilities(Level.L2) == Capabilities("owner_or_safety", True, False, False)
    l3 = capabilities(Level.L3)
    assert (l3.new_workers, l3.llama_loaded) == ("safety", False)
    assert l3.text_reflex_dock_only and l3.motion_limited_to_stop_dock_retreat
    for lvl in Level:
        assert capabilities(lvl).stop_path_degraded is False


@pytest.mark.parametrize(
    "state,expected",
    [
        (Thermal.NOMINAL, (False, False, False, False)),
        (Thermal.FAIR, (True, False, False, False)),
        (Thermal.SERIOUS, (True, True, True, False)),
        (Thermal.CRITICAL, (True, True, True, True)),
    ],
)
def test_thermal_actions_every_state(
    state: Thermal, expected: tuple[bool, bool, bool, bool]
) -> None:
    a = thermal_actions(state)
    assert (
        a.stop_batch,
        a.cut_vision_fps,
        a.suspend_consolidation,
        a.stop_and_text_only,
    ) == expected


# ---- shedders -------------------------------------------------------------------------------


def test_shed_order_is_measured_mb_per_second_of_disruption_and_unmeasured_last() -> None:
    book = ShedBook()
    book.stats = {"a": ShedStat(100.0, 10.0), "b": ShedStat(50.0, 1.0)}  # scores 10 and 50
    rig = Rig(book=book)
    events: list[str] = []
    for name in ("c", "a", "b"):
        rig.gov.register(FakeShedder(name, rig.mem, events=events))
    assert [s.name for s in rig.gov.ranked_shedders()] == ["b", "a", "c"]
    rig.run(70, usage=UsageState.AMBER)
    assert events == ["shed:b", "shed:a", "shed:c"]


def test_equal_scores_break_ties_by_name() -> None:
    rig = Rig()
    for name in ("z", "m", "a"):
        rig.gov.register(FakeShedder(name, rig.mem))
    assert [s.name for s in rig.gov.ranked_shedders()] == ["a", "m", "z"]


def test_est_mb_is_measured_from_rss_before_and_after_not_declared() -> None:
    rig = Rig()
    rig.gov.register(FakeShedder("stt", rig.mem, mb=250.0))
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.book.stats["stt"].est_mb == pytest.approx(250.0)
    assert rig.gov.book.stats["stt"].sheds == 1


def test_shed_that_does_not_lower_rss_records_zero_never_negative() -> None:
    rig = Rig()
    rig.gov.register(FakeShedder("x", rig.mem, mb=-80.0))  # RSS went up while shedding
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.book.stats["x"].est_mb == 0.0


def test_shedders_act_at_their_min_level_and_restore_in_reverse_one_level_at_a_time() -> None:
    rig = Rig()
    events: list[str] = []
    for name, lvl in (("s1", 1), ("s2", 2), ("s3", 3)):
        rig.gov.register(FakeShedder(name, rig.mem, min_level=lvl, events=events))
    rig.run(70, pressure_level=4)  # straight to L3: all three
    assert sorted(events) == ["shed:s1", "shed:s2", "shed:s3"]
    assert rig.gov.shed_names and set(rig.gov.shed_names) == {"s1", "s2", "s3"}
    events.clear()
    rig.run(130, pressure_level=1)
    assert rig.gov.level == Level.L2 and events == ["restore:s3"]
    rig.run(130, pressure_level=1)
    assert rig.gov.level == Level.L1 and events == ["restore:s3", "restore:s2"]
    rig.run(130, pressure_level=1)
    assert rig.gov.level == Level.L0
    assert events == ["restore:s3", "restore:s2", "restore:s1"]
    assert rig.gov.shed_names == ()
    assert rig.mem["rss"] == pytest.approx(4000.0), "everything given back"


def test_l2_shedder_is_not_shed_at_l1() -> None:
    rig = Rig()
    events: list[str] = []
    rig.gov.register(FakeShedder("lean", rig.mem, min_level=2, events=events))
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.level == Level.L1 and events == []
    rig.run(70, usage=UsageState.AMBER)
    assert rig.gov.level == Level.L2 and events == ["shed:lean"]


def test_failing_shedder_does_not_break_the_governor_or_the_others() -> None:
    rig = Rig()
    events: list[str] = []
    rig.gov.register(FakeShedder("bad", rig.mem, events=events, fail_shed=True))
    rig.gov.register(FakeShedder("good", rig.mem, events=events))
    trs = rig.run(70, usage=UsageState.AMBER)
    assert trs[0][1].shed == ("good",)
    assert rig.gov.shed_names == ("good",)


def test_failing_restore_keeps_the_shedder_marked_shed() -> None:
    rig = Rig()
    events: list[str] = []
    rig.gov.register(FakeShedder("stuck", rig.mem, events=events, fail_restore=True))
    rig.run(70, usage=UsageState.AMBER)
    rig.run(130, usage=UsageState.GREEN)
    assert rig.gov.level == Level.L0
    assert rig.gov.shed_names == ("stuck",)


def test_restore_duration_is_recorded_as_disruption() -> None:
    rig = Rig()
    rig.gov.register(FakeShedder("llm", rig.mem, clock=rig.clock, restore_cost_s=2.0, events=[]))
    rig.run(70, usage=UsageState.AMBER)
    rig.run(130, usage=UsageState.GREEN)
    assert rig.gov.book.stats["llm"].disruption_s == pytest.approx(2.0)


def test_duplicate_shedder_name_is_refused() -> None:
    rig = Rig()
    rig.gov.register(FakeShedder("a", rig.mem))
    with pytest.raises(ValueError, match="already registered"):
        rig.gov.register(FakeShedder("a", rig.mem))


def test_shedders_json_round_trip_and_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "state" / "shedders.json"
    rig = Rig(book=ShedBook(path))
    rig.gov.register(FakeShedder("stt", rig.mem, mb=120.0))
    rig.run(70, usage=UsageState.AMBER)
    assert path.is_file()
    again = ShedBook(path)
    again.load()
    assert again.stats["stt"].est_mb == pytest.approx(120.0)
    assert not [p for p in path.parent.iterdir() if p.name != "shedders.json"], "no temp left"
    path.write_text("{not json", encoding="utf-8")
    broken = ShedBook(path)
    broken.load()
    assert broken.stats == {}
    path.write_text(json.dumps({"x": {"est_mb": "many"}}), encoding="utf-8")
    broken.load()
    assert broken.stats == {}


def test_record_shed_result_for_late_memory_return() -> None:
    rig = Rig()
    rig.gov.record_shed_result("tts", 900.0, 600.0)
    assert rig.gov.book.stats["tts"].est_mb == pytest.approx(300.0)


# ---- bus events, announcements --------------------------------------------------------------


def test_level_changes_are_published_in_order() -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None
    rig.run(70, usage=UsageState.AMBER)
    rig.run(300, usage=UsageState.GREEN)
    got = [e.level for e in rig.bus.of(TOPIC_GOVERNOR)]
    assert got == ["L1", "L0"]
    assert all(isinstance(e, GovernorLevelChanged) for e in rig.bus.of(TOPIC_GOVERNOR))


def test_announcements_at_most_once_per_hour_per_level() -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None

    def blip() -> None:
        rig.run(65, usage=UsageState.AMBER)  # enter L1, leave before L2
        rig.run(200, usage=UsageState.GREEN)  # back to L0

    blip()
    blip()
    keys = [e.text_key for e in rig.bus.of(TOPIC_ANNOUNCE)]
    assert keys == ["governor.l1", "governor.l0"], "second blip within the hour is silent"
    assert all(isinstance(e, Announce) and e.kind == "governor" for e in rig.bus.of(TOPIC_ANNOUNCE))
    rig.run(3600, usage=UsageState.GREEN)
    blip()
    keys = [e.text_key for e in rig.bus.of(TOPIC_ANNOUNCE)]
    assert keys == ["governor.l1", "governor.l0", "governor.l1", "governor.l0"]
    assert len(rig.bus.of(TOPIC_GOVERNOR)) == 6, "every transition is still published"


def test_thermal_changes_are_published_once_per_change() -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None
    rig.run(30, thermal=Thermal.FAIR)
    rig.run(30, thermal=Thermal.NOMINAL)
    got = rig.bus.of(TOPIC_THERMAL)
    assert [e.level for e in got] == ["FAIR", "NOMINAL"]
    assert all(isinstance(e, ThermalChanged) for e in got)


def test_no_bus_is_fine() -> None:
    rig = Rig()
    rig.run(70, pressure_level=4)
    assert rig.gov.level == Level.L3


# ---- state file, config ----------------------------------------------------------------------


def test_snapshot_and_write_state(tmp_path: Path) -> None:
    rig = Rig()
    rig.gov.register(FakeShedder("stt", rig.mem))
    rig.run(70, pressure_level=4)
    path = tmp_path / "governor.json"
    rig.gov.write_state(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["level"] == "L3"
    assert "pressure_4" in data["reasons"]
    assert data["shed"] == ["stt"]
    assert data["capabilities"]["llama_loaded"] is False
    assert data["capabilities"]["stop_path_degraded"] is False
    assert [p.name for p in tmp_path.iterdir()] == ["governor.json"]


def test_policy_from_config_keeps_defaults_and_takes_matching_fields() -> None:
    assert GovernorPolicy.from_config(GovernorCfg()) == GovernorPolicy()
    quick = GovernorPolicy.from_config(SimpleNamespace(up_after_s=10.0, unknown=1))
    assert quick.up_after_s == 10.0 and quick.down_after_s == 120.0
    rig = Rig(quick)
    rig.run(20, pressure_level=4)
    assert rig.gov.level == Level.L3
