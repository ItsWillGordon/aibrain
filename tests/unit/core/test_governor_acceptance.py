"""Governor acceptance: scripted PressureSource 1 -> 2 -> 4 -> 1, shed order, hysteresis.

The rules under test: levels, hysteresis (up after 60 s, down after 120 s of clear signals),
pressure level 2 ALONE never triggers L1, shedders ranked by MB freed per second of disruption,
transitions announced at most once per hour. The stop path at every level is covered in
tests/unit/safety/test_core_stop_independent_of_governor.py.
Inputs are PressureSample values of the shape the real source produces (monotonic counters, a
steady compressor, pressure level 1/2/4) delivered through ScriptedPressureSource, with a
ManualClock ticked every 5 s like the supervisor sampler. Tolerances are wide on purpose: a
fall may land one sampler tick after the nominal 120 s.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aibrain.core.bus import Bus
from aibrain.core.clock import ManualClock
from aibrain.core.events import Announce, GovernorLevelChanged
from aibrain.core.governor import (
    TOPIC_ANNOUNCE,
    TOPIC_GOVERNOR,
    Governor,
    Level,
    ShedBook,
    ShedStat,
    Transition,
    WorkerKind,
)
from aibrain.core.pressure import (
    PressureSample,
    ScriptedPressureSource,
    Thermal,
)

pytestmark = pytest.mark.unit

TICK = 5.0
START_NS = 1_000_000_000_000
UP_S = 60.0
DOWN_S = 120.0


class RecBus(Bus):
    def __init__(self, clock: ManualClock) -> None:
        super().__init__(clock)
        self.log: list[tuple[str, Any]] = []

    def publish(self, topic: str, event: Any) -> None:
        self.log.append((topic, event))
        super().publish(topic, event)

    def of(self, topic: str) -> list[Any]:
        return [e for t, e in self.log if t == topic]


class FakeShedder:
    def __init__(self, name: str, min_level: int, events: list[str], mem: dict[str, float]) -> None:
        self.name = name
        self.min_level = min_level
        self._events = events
        self._mem = mem

    @property
    def est_mb(self) -> float:
        return 0.0

    def shed(self) -> None:
        self._events.append("shed:" + self.name)
        self._mem["rss"] -= 100.0

    def restore(self) -> None:
        self._events.append("restore:" + self.name)
        self._mem["rss"] += 100.0


class Rig:
    """Governor + scripted source + manual clock, one sampler tick at a time."""

    def __init__(self, *, bus: bool = False) -> None:
        self.clock = ManualClock(start_ns=START_NS)
        self.bus = RecBus(self.clock) if bus else None
        self.events: list[str] = []
        self.mem = {"rss": 4000.0}
        self.book = ShedBook()
        self.gov = Governor(
            self.clock, bus=self.bus, rss_probe=lambda: self.mem["rss"], book=self.book
        )
        self.src = ScriptedPressureSource([PressureSample(pressure_level=1)])
        self.gov.observe(self.src.read())  # baseline at t = 0
        self.t0 = self.clock.monotonic_ns()
        self.transitions: list[tuple[float, Transition]] = []

    @property
    def now_s(self) -> float:
        return (self.clock.monotonic_ns() - self.t0) / 1e9

    def run(self, seconds: float, **fields: Any) -> list[tuple[float, Transition]]:
        """Hold the given fields for `seconds`, one sample per 5 s tick (counters unchanged)."""
        out: list[tuple[float, Transition]] = []
        for _ in range(round(seconds / TICK)):
            self.clock.advance(TICK)
            if fields:
                self.src.change(**fields)
            tr = self.gov.observe(self.src.read())
            if tr is not None:
                out.append((self.now_s, tr))
                self.transitions.append((self.now_s, tr))
        return out

    def add_shedders(self) -> None:
        # Measured results (est_mb is measured, ranked by MB freed per second).
        scored = {
            "vision": ShedStat(est_mb=300.0, disruption_s=1.0, sheds=1),  # 300 MB/s
            "cache": ShedStat(est_mb=500.0, disruption_s=5.0, sheds=1),  # 100 MB/s
            "consolidation": ShedStat(est_mb=200.0, disruption_s=1.0, sheds=1),  # 200 MB/s
            "llama": ShedStat(est_mb=2000.0, disruption_s=20.0, sheds=1),  # 100 MB/s, name tie
        }
        self.book.stats.update(scored)
        levels = {"vision": 1, "cache": 1, "consolidation": 2, "llama": 3}
        for name, lvl in levels.items():
            self.gov.register(FakeShedder(name, lvl, self.events, self.mem))


def _levels(rig: Rig) -> list[tuple[str, str]]:
    return [(tr.old.name, tr.new.name) for _, tr in rig.transitions]


def test_sequence_1_2_4_1_levels_and_times() -> None:
    rig = Rig()
    rig.run(120)  # pressure 1: normal
    assert rig.gov.level is Level.L0

    # pressure 2 alone: logged as expected, never L1, even for 10 minutes
    assert rig.run(600, pressure_level=2) == []
    assert rig.gov.level is Level.L0
    assert rig.gov.pressure2_samples >= 100

    # pressure 4: L3 only after it has held 60 s
    t4 = rig.now_s
    assert rig.run(UP_S - 2 * TICK, pressure_level=4) == []
    assert rig.gov.level is Level.L0
    rig.run(3 * TICK, pressure_level=4)
    assert rig.gov.level is Level.L3
    rise = [(t, tr) for t, tr in rig.transitions if tr.new is Level.L3]
    assert len(rise) == 1
    t_rise = rise[0][0]
    assert UP_S <= t_rise - t4 <= UP_S + 2 * TICK
    assert rise[0][1].old is Level.L0
    assert "pressure_4" in rise[0][1].reasons

    # back to pressure 1: one level per 120 s of clear signals, L3 -> L2 -> L1 -> L0
    tc = rig.now_s
    assert rig.run(DOWN_S - 2 * TICK, pressure_level=1) == []
    assert rig.gov.level is Level.L3
    rig.run(3 * TICK, pressure_level=1)
    assert rig.gov.level is Level.L2
    rig.run(DOWN_S + 3 * TICK, pressure_level=1)
    assert rig.gov.level is Level.L1
    rig.run(DOWN_S + 3 * TICK, pressure_level=1)
    assert rig.gov.level is Level.L0

    falls = [(t, tr) for t, tr in rig.transitions if tr.new < tr.old]
    assert [(tr.old, tr.new) for _, tr in falls] == [
        (Level.L3, Level.L2),
        (Level.L2, Level.L1),
        (Level.L1, Level.L0),
    ]
    assert DOWN_S <= falls[0][0] - tc <= DOWN_S + 2 * TICK
    for i in range(1, len(falls)):
        assert DOWN_S <= falls[i][0] - falls[i - 1][0] <= DOWN_S + 3 * TICK


def test_up_hysteresis_short_spike_does_not_raise() -> None:
    rig = Rig()
    assert rig.run(UP_S - 2 * TICK, pressure_level=4) == []
    rig.run(120, pressure_level=1)  # spike gone before 60 s
    assert rig.gov.level is Level.L0
    assert rig.transitions == []
    # the spike did not leave a running timer behind: a second 55 s spike still does nothing
    assert rig.run(UP_S - 2 * TICK, pressure_level=4) == []
    assert rig.gov.level is Level.L0


def test_down_hysteresis_flapping_signal_holds_level() -> None:
    rig = Rig()
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    assert rig.gov.level is Level.L3
    for _ in range(4):  # clear for 100 s, then the signal returns: the 120 s clock restarts
        assert rig.run(DOWN_S - 4 * TICK, pressure_level=1) == []
        assert rig.run(2 * TICK, pressure_level=4) == []
        assert rig.gov.level is Level.L3
    assert [tr.new for _, tr in rig.transitions] == [Level.L3]


def test_shed_order_ranked_by_measured_mb_per_second_and_restored_in_reverse() -> None:
    rig = Rig()
    rig.add_shedders()
    # stepwise: AMBER-free path to each level using the signals that define them
    from aibrain.core.pressure import UsageState

    rig.run(UP_S + 3 * TICK, usage=UsageState.AMBER)
    assert rig.gov.level is Level.L1
    # L1 sheds only min_level 1 shedders, best MB/s first: vision 300 > cache 100
    assert rig.events == ["shed:vision", "shed:cache"]

    rig.run(UP_S + 3 * TICK, thermal=Thermal.SERIOUS)
    assert rig.gov.level is Level.L2
    assert rig.events[2:] == ["shed:consolidation"]

    rig.run(UP_S + 3 * TICK, pressure_level=4)
    assert rig.gov.level is Level.L3
    assert rig.events[3:] == ["shed:llama"]
    assert rig.gov.shed_names == ("vision", "cache", "consolidation", "llama")

    # everything clears: each fall restores what that level shed, last shed first
    rig.run(
        3 * (DOWN_S + 3 * TICK) + 2 * TICK,
        usage=UsageState.GREEN,
        thermal=Thermal.NOMINAL,
        pressure_level=1,
    )
    assert rig.gov.level is Level.L0
    restores = [e for e in rig.events if e.startswith("restore:")]
    assert restores == ["restore:llama", "restore:consolidation", "restore:cache", "restore:vision"]
    assert rig.gov.shed_names == ()


def test_jump_to_l3_sheds_everything_in_rank_order() -> None:
    # the 1-2-4-1 acceptance path goes L0 -> L3 in one transition: all levels' shedders go,
    # still best MB per second first (vision 300, consolidation 200, cache 100, llama 100)
    rig = Rig()
    rig.add_shedders()
    rig.run(120, pressure_level=1)
    rig.run(120, pressure_level=2)
    assert rig.events == []  # pressure 2 sheds nothing
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    assert rig.gov.level is Level.L3
    assert rig.events == ["shed:vision", "shed:consolidation", "shed:cache", "shed:llama"]
    # the shed was MEASURED (RSS before/after), not declared
    assert rig.book.stats["vision"].est_mb == pytest.approx(100.0)
    assert rig.mem["rss"] == pytest.approx(3600.0)


def test_capabilities_and_workers_at_each_level_after_the_sequence() -> None:
    rig = Rig()
    expect = {
        Level.L0: ("any", True, False),
        Level.L1: ("any", True, False),
        Level.L2: ("owner_or_safety", True, False),
        Level.L3: ("safety", False, True),
    }
    admit = {
        Level.L0: {
            WorkerKind.NORMAL: True,
            WorkerKind.OWNER_EXPLICIT: True,
            WorkerKind.SAFETY: True,
        },
        Level.L1: {
            WorkerKind.NORMAL: True,
            WorkerKind.OWNER_EXPLICIT: True,
            WorkerKind.SAFETY: True,
        },
        Level.L2: {
            WorkerKind.NORMAL: False,
            WorkerKind.OWNER_EXPLICIT: True,
            WorkerKind.SAFETY: True,
        },
        Level.L3: {
            WorkerKind.NORMAL: False,
            WorkerKind.OWNER_EXPLICIT: False,
            WorkerKind.SAFETY: True,
        },
    }
    from aibrain.core.pressure import UsageState

    seen: dict[Level, bool] = {}

    def check() -> None:
        lvl = rig.gov.level
        caps = rig.gov.capabilities
        assert (caps.new_workers, caps.llama_loaded, caps.text_reflex_dock_only) == expect[lvl]
        assert caps.stop_path_degraded is False
        for kind, ok in admit[lvl].items():
            assert rig.gov.admit_worker(kind) is ok, (lvl, kind)
        seen[lvl] = True

    check()
    rig.run(UP_S + 3 * TICK, usage=UsageState.AMBER)
    check()
    rig.run(UP_S + 3 * TICK, thermal=Thermal.SERIOUS)
    check()
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    check()
    assert set(seen) == set(Level)


def test_events_and_announcement_once_per_hour() -> None:
    rig = Rig(bus=True)
    assert rig.bus is not None
    # first pass through the sequence
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    rig.run(3 * (DOWN_S + 3 * TICK) + 2 * TICK, pressure_level=1)
    assert rig.gov.level is Level.L0
    # second pass, well inside one hour
    assert rig.now_s < 3600
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    assert rig.gov.level is Level.L3

    changes = rig.bus.of(TOPIC_GOVERNOR)
    assert all(isinstance(e, GovernorLevelChanged) for e in changes)
    assert [e.level for e in changes] == ["L3", "L2", "L1", "L0", "L3"]
    announces = [e for e in rig.bus.of(TOPIC_ANNOUNCE) if isinstance(e, Announce)]
    keys = [e.text_key for e in announces]
    assert keys.count("governor.l3") == 1  # the second L3 within the hour is not announced again
    assert keys.count("governor.l2") == 1
    assert keys.count("governor.l1") == 1

    # an hour later it may be announced again
    rig.run(3 * (DOWN_S + 3 * TICK) + 2 * TICK, pressure_level=1)
    rig.run(3700, pressure_level=1)
    rig.run(UP_S + 3 * TICK, pressure_level=4)
    keys = [e.text_key for e in rig.bus.of(TOPIC_ANNOUNCE) if isinstance(e, Announce)]
    assert keys.count("governor.l3") == 2


def test_thermal_serious_then_critical_and_state_file(tmp_path: Path) -> None:
    rig = Rig()
    rig.run(UP_S + 3 * TICK, thermal=Thermal.SERIOUS)
    assert rig.gov.level is Level.L2
    rig.run(UP_S + 3 * TICK, thermal=Thermal.CRITICAL)
    assert rig.gov.level is Level.L3
    path = tmp_path / "governor.json"
    rig.gov.write_state(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["level"] == "L3"
    assert data["thermal"] == "CRITICAL"
    assert data["capabilities"]["stop_path_degraded"] is False
    assert data["capabilities"]["llama_loaded"] is False
    assert "thermal_critical" in data["reasons"]


def test_unchanged_pressure_2_with_load_signal_still_rises() -> None:
    # pressure 2 is not a signal, but it must not mask one: pressure 2 + AMBER reaches L1
    from aibrain.core.pressure import UsageState

    rig = Rig()
    rig.run(UP_S + 3 * TICK, pressure_level=2, usage=UsageState.AMBER)
    assert rig.gov.level is Level.L1
