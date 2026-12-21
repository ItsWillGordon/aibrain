"""The Governor reads the free-memory thresholds as a signal.

Inputs are what the real producers make: `SystemPressureSource.read()` over recorded `vm_stat`
output (a live capture of the 8 GB machine) and PressureSample sequences ticked every 5 s like
the supervisor. Free memory is the available figure (free + inactive + speculative + purgeable).
Measured on that machine: idle 1971-2029 MB, a 1.5 GB hold 1299-1318 MB.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.governor import Governor, GovernorPolicy, Level, Transition
from aibrain.core.pressure import (
    SWAPUSAGE_ARGV,
    THERM_ARGV,
    VM_STAT_ARGV,
    ParseError,
    PressureSample,
    SystemPressureSource,
    parse_available_mb,
)

pytestmark = pytest.mark.unit

TICK = 5.0
START_NS = 1_000_000_000_000

# Live `vm_stat` of that machine (16 KiB pages): available = 154189 pages = 2409.2 MB.
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4482.
Pages active:                                 148352.
Pages inactive:                               139686.
Pages speculative:                              7890.
Pages throttled:                                   0.
Pages wired down:                              82937.
Pages purgeable:                                2131.
"Translation faults":                     2765921519.
Pages occupied by compressor:                 105300.
Pageouts:                                      22279.
Swapouts:                                     225060.
"""
AVAILABLE_MB = (4482 + 139686 + 7890 + 2131) * 16384 / (1024 * 1024)
SWAPUSAGE = "total = 2048.00M  used = 330.38M  free = 1717.62M  (encrypted)\n"
THERM = "Note: No thermal warning level has been recorded\n"


class Rig:
    def __init__(self, policy: GovernorPolicy | None = None, **first: Any) -> None:
        self.clock = ManualClock(start_ns=START_NS)
        self.gov = Governor(self.clock, policy)
        self.s = PressureSample(**first)
        self.gov.observe(self.s)

    def run(self, seconds: float, **fixed: Any) -> list[Transition]:
        out: list[Transition] = []
        for _ in range(round(seconds / TICK)):
            self.clock.advance(TICK)
            self.s = dataclasses.replace(self.s, **fixed)
            tr = self.gov.observe(self.s)
            if tr is not None:
                out.append(tr)
        return out


# the shared available-memory parser -----------------------------------------------------------


def test_available_mb_is_free_inactive_speculative_purgeable() -> None:
    assert parse_available_mb(VM_STAT) == pytest.approx(AVAILABLE_MB)
    assert AVAILABLE_MB > 2000.0, "a quiet Mac is far above the l1 default"


def test_available_mb_uses_the_page_size_in_the_header() -> None:
    intel = VM_STAT.replace("16384", "4096")
    assert parse_available_mb(intel) == pytest.approx(AVAILABLE_MB / 4)


def test_available_mb_absent_label_counts_zero() -> None:
    no_purgeable = "\n".join(ln for ln in VM_STAT.splitlines() if "purgeable" not in ln)
    assert parse_available_mb(no_purgeable) == pytest.approx(AVAILABLE_MB - 2131 * 16384 / 1048576)


@pytest.mark.parametrize(
    "text",
    ["", "Pages free: 10.\n", "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"],
)
def test_available_mb_unrecognised_output_raises(text: str) -> None:
    with pytest.raises(ParseError):
        parse_available_mb(text)


class _Runner:
    def __init__(self, vm_text: str) -> None:
        self.vm_text = vm_text

    def __call__(self, argv: Sequence[str]) -> str:
        key = tuple(argv)
        if key == VM_STAT_ARGV:
            return self.vm_text
        if key == SWAPUSAGE_ARGV:
            return SWAPUSAGE
        if key == THERM_ARGV:
            return THERM
        raise AssertionError(f"unexpected command {key}")


def test_system_source_carries_the_available_figure() -> None:
    s = SystemPressureSource(_Runner(VM_STAT), level_reader=lambda: 1).read()
    assert s.free_mb == pytest.approx(AVAILABLE_MB)


def test_system_source_without_free_pages_gives_none_not_a_failure() -> None:
    only_trusted = "\n".join(
        ln
        for ln in VM_STAT.splitlines()
        if not ln.startswith(("Pages free", "Pages inactive", "Pages speculative", "Pages purge"))
    )
    s = SystemPressureSource(_Runner(only_trusted), level_reader=lambda: 1).read()
    assert s.free_mb is None
    assert s.pageouts == 22279 and s.compressor_mb > 0


# the Governor's free-memory signal ------------------------------------------------------------


@pytest.mark.parametrize(
    "free_mb,level,reason",
    [
        (None, Level.L0, None),  # unknown: no signal
        (2400.0, Level.L0, None),
        (1971.0, Level.L0, None),  # measured idle minimum
        (1601.0, Level.L0, None),
        (1600.0, Level.L1, "free_l1"),  # at the threshold counts
        (1299.0, Level.L1, "free_l1"),  # measured 1.5 GB hold minimum
        (1001.0, Level.L1, "free_l1"),  # the first l2; idle with the local model loaded is 818-1044
        (651.0, Level.L1, "free_l1"),
        (650.0, Level.L2, "free_l2"),  # the current l2 (was 1000)
        (601.0, Level.L2, "free_l2"),
        (600.0, Level.L3, "free_l3"),
        (100.0, Level.L3, "free_l3"),
    ],
)
def test_sustained_free_level_sets_the_governor_level(
    free_mb: float | None, level: Level, reason: str | None
) -> None:
    rig = Rig(free_mb=2400.0)
    trs = rig.run(70, free_mb=free_mb)
    assert rig.gov.level == level
    if reason is None:
        assert trs == []
    else:
        assert trs[-1].new == level and reason in trs[-1].reasons


def test_free_l1_holds_l1_and_never_escalates_to_l2() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1300.0)
    assert rig.gov.level == Level.L1
    rig.run(600, free_mb=1300.0)  # ten minutes at the 1.5 GB-hold level
    assert rig.gov.level == Level.L1


def test_free_below_l1_waits_for_up_after_s() -> None:
    rig = Rig(free_mb=2400.0)
    assert rig.run(55, free_mb=1300.0) == []
    assert rig.gov.level == Level.L0
    assert [t.new for t in rig.run(10, free_mb=1300.0)] == [Level.L1]


def test_short_dip_does_not_raise() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(30, free_mb=1300.0)
    rig.run(10, free_mb=2000.0)  # clear: the sustain clock restarts
    rig.run(30, free_mb=1300.0)
    assert rig.gov.level == Level.L0


def test_recovery_uses_the_existing_hysteresis() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1300.0)
    assert rig.gov.level == Level.L1
    rig.run(115, free_mb=2000.0)
    assert rig.gov.level == Level.L1  # not yet down_after_s
    rig.run(10, free_mb=2000.0)
    assert rig.gov.level == Level.L0


def test_recovery_from_l3_steps_down_to_the_level_the_free_figure_justifies() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=300.0)
    assert rig.gov.level == Level.L3
    levels = [t.new for t in rig.run(300, free_mb=1300.0)]
    assert levels == [Level.L2, Level.L1]
    assert rig.gov.level == Level.L1  # 1300 MB is still an L1 signal


def test_free_signal_combines_with_the_other_signals() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1300.0, pressure_level=4)
    assert rig.gov.level == Level.L3
    last = rig.gov.transitions[-1]
    assert "pressure_4" in last.reasons and "free_l1" in last.reasons


def test_thresholds_come_from_the_policy() -> None:
    quick = GovernorPolicy(l1_free_mb=1000, l2_free_mb=700, l3_free_mb=400, up_after_s=10.0)
    rig = Rig(quick, free_mb=2400.0)
    rig.run(15, free_mb=1200.0)
    assert rig.gov.level == Level.L0  # 1200 is above this policy's l1
    rig.run(15, free_mb=900.0)
    assert rig.gov.level == Level.L1


def test_policy_takes_the_free_thresholds_from_the_config_section() -> None:
    cfg = GovernorCfg(l1_free_mb=1800, l2_free_mb=1200, l3_free_mb=700)
    pol = GovernorPolicy.from_config(cfg)
    assert (pol.l1_free_mb, pol.l2_free_mb, pol.l3_free_mb) == (1800, 1200, 700)
    assert GovernorPolicy.from_config(SimpleNamespace(up_after_s=10.0)).l1_free_mb == 1600


def test_defaults_sit_between_the_measured_idle_and_hold() -> None:
    cfg = GovernorCfg()
    assert cfg.l1_free_mb == 1600 and cfg.l2_free_mb == 650 and cfg.l3_free_mb == 600
    assert 1318 < cfg.l1_free_mb < 1971, "L1 above the 1.5 GB hold maximum, under the idle minimum"
    assert 1318 > cfg.l2_free_mb, "a 1.5 GB hold must never reach L2"


# ---- release margin (V-last G1): a shedder that frees memory cannot flap its own signal ----------


def closed_loop(rig: Rig, seconds: float, loaded_mb: float, freed_mb: float) -> list[Transition]:
    """Free memory as the producer makes it: `loaded_mb` while level L0 (model loaded), `loaded_mb
    + freed_mb` once the governor has shed (level >= L1)."""
    out: list[Transition] = []
    for _ in range(round(seconds / TICK)):
        rig.clock.advance(TICK)
        shed = rig.gov.level >= Level.L1
        rig.s = dataclasses.replace(rig.s, free_mb=loaded_mb + (freed_mb if shed else 0.0))
        tr = rig.gov.observe(rig.s)
        if tr is not None:
            out.append(tr)
    return out


def test_a_shed_that_frees_memory_does_not_flap_the_level() -> None:
    rig = Rig(free_mb=2400.0)
    trs = closed_loop(rig, 1800, loaded_mb=1300.0, freed_mb=400.0)  # 1300 -> 1700 after the shed
    assert [t.new for t in trs] == [Level.L1]  # one rise, no fall, no second rise in 30 minutes
    assert rig.gov.level == Level.L1


def test_without_the_margin_the_same_loop_flaps() -> None:
    rig = Rig(GovernorPolicy(free_release_margin_mb=0), free_mb=2400.0)
    trs = closed_loop(rig, 1800, loaded_mb=1300.0, freed_mb=400.0)
    assert [t.new for t in trs[:3]] == [Level.L1, Level.L0, Level.L1]  # the V-last G1 sawtooth


def test_the_signal_clears_only_above_the_threshold_plus_the_margin() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1300.0)
    rig.run(300, free_mb=1800.0)  # exactly l1 + 200: still held
    assert rig.gov.level == Level.L1
    trs = rig.run(130, free_mb=1801.0)  # above: clears, then down_after_s
    assert [t.new for t in trs] == [Level.L0]


def test_a_sawtooth_around_l1_stays_in_the_hold_band() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1500.0)
    assert rig.gov.level == Level.L1
    for _ in range(60):  # 1550 <-> 1750 every tick for five minutes
        rig.run(5, free_mb=1750.0)
        rig.run(5, free_mb=1550.0)
    assert rig.gov.level == Level.L1
    assert [t.new for t in rig.gov.transitions] == [Level.L1]


def test_each_band_is_held_to_its_own_threshold_plus_the_margin() -> None:
    # the first calibration's bands (l2 1000), where each band and its margin are wide apart
    rig = Rig(GovernorPolicy(l2_free_mb=1000), free_mb=2400.0)
    rig.run(70, free_mb=300.0)
    assert rig.gov.level == Level.L3
    rig.run(300, free_mb=700.0)  # an L2 figure, but inside l3 + margin: L3 is held
    assert rig.gov.level == Level.L3
    assert [t.new for t in rig.run(130, free_mb=850.0)] == [Level.L2]  # released to the L2 band
    rig.run(300, free_mb=1100.0)  # an L1 figure, but inside l2 + margin: L2 is held
    assert rig.gov.level == Level.L2
    assert [t.new for t in rig.run(130, free_mb=1300.0)] == [Level.L1]  # released to the L1 band


def test_a_missing_free_figure_drops_the_held_band() -> None:
    rig = Rig(free_mb=2400.0)
    rig.run(70, free_mb=1500.0)
    assert rig.gov.level == Level.L1
    assert [t.new for t in rig.run(130, free_mb=None)] == [Level.L0]


def test_the_margin_is_a_policy_field_with_a_default_that_covers_a_small_shed() -> None:
    assert GovernorPolicy().free_release_margin_mb == 200
    assert (
        GovernorPolicy.from_config(
            SimpleNamespace(free_release_margin_mb=300)
        ).free_release_margin_mb
        == 300
    )
