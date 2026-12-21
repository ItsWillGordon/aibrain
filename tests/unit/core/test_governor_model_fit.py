"""The governor replays a recorded steady state of the 8 GB machine with the local model
loaded in llama-server (4.35 GB wired) and the voice model idle.

Recorded read-only over about six minutes (`vm_stat`, `sysctl
kern.memorystatus_vm_pressure_level`, `vm.swapusage`): available memory (free + inactive +
speculative + purgeable, the governor's figure) 677-1044 MB, wired 4.35 GB, compressor
1480-1874 MB, kernel pressure 2 (warn) on every sample. The current defaults keep that steady
state at L1; the first calibration held it at L2. Every L3 signal is unchanged.
"""

from __future__ import annotations

import dataclasses
import math

from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.governor import Governor, GovernorPolicy, Level
from aibrain.core.pressure import PressureSample, parse_available_mb

TICK = 2.0  # the supervisor's [governor] sample_s
START_NS = 1_000_000_000_000
NS = 1_000_000_000
FIRST_CAL = GovernorPolicy(l2_free_mb=1000, compressor_growth_mb=300.0)  # the first calibration

# The machine's `vm_stat` just before the recording, verbatim (ignored counter lines trimmed).
VM_STAT_LOADED = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     6821.
Pages active:                                  47476.
Pages inactive:                                48731.
Pages speculative:                              1245.
Pages throttled:                                   0.
Pages wired down:                             287474.
Pages purgeable:                                  34.
Pages occupied by compressor:                  96904.
Pageouts:                                      11974.
Swapouts:                                      94476.
"""

# (seconds, available MB, compressor MB, pageouts, swapouts, swap used MB), from the recording.
Row = tuple[float, float, float, int, int, float]
TRACE: tuple[Row, ...] = (
    (0, 994, 1510, 11991, 94476, 844.19),
    (18, 946, 1526, 11993, 94476, 844.19),
    (36, 1044, 1519, 11993, 94476, 844.19),
    (54, 978, 1480, 11993, 94476, 844.19),
    (72, 945, 1480, 11993, 94476, 836.19),
    (90, 946, 1486, 11993, 94476, 836.19),
    (108, 939, 1530, 11993, 94476, 836.19),
    (126, 931, 1533, 11993, 94476, 836.19),
    (144, 876, 1619, 12007, 94476, 836.19),
    (162, 720, 1874, 12265, 96488, 819.62),  # a burst: 2012 swapouts, compressor +255 MB
    (180, 789, 1760, 12476, 96488, 819.62),
    (198, 817, 1699, 12528, 96488, 819.62),
    (216, 810, 1668, 12558, 96488, 819.62),
    (234, 677, 1732, 12630, 96488, 819.62),  # the lowest available figure recorded
    (252, 818, 1688, 12669, 96488, 819.62),
    (258, 847, 1670, 12669, 96488, 819.62),
    (264, 870, 1652, 12669, 96488, 819.62),
    (270, 838, 1674, 12674, 96488, 819.62),
    (276, 839, 1658, 12674, 96488, 819.62),
    (282, 846, 1641, 12674, 96488, 819.62),
    (288, 848, 1648, 12674, 96488, 819.62),
    (294, 855, 1664, 12674, 96488, 819.62),
    (300, 853, 1669, 12674, 96488, 819.62),
    (306, 850, 1660, 12674, 96488, 819.62),
    (312, 854, 1663, 12674, 96488, 819.62),
    (318, 838, 1696, 12674, 96488, 819.62),
    (324, 839, 1675, 12682, 96488, 819.62),
    (330, 850, 1677, 12682, 96488, 819.62),
    (336, 844, 1691, 12684, 96488, 811.62),
    (342, 842, 1682, 12684, 96488, 811.62),
    (348, 848, 1672, 12684, 96488, 811.62),
    (354, 847, 1659, 12684, 96488, 811.62),
    (360, 852, 1655, 12684, 96488, 811.62),
    (366, 861, 1657, 12684, 96488, 811.62),
)
VOICE_MB = 145.0  # voice worker RSS with its model loaded: 131-180 MB against an idle 35-40 MB


def samples(
    repeats: int, *, minus_mb: float = 0.0, trace: tuple[Row, ...] = (), **over: object
) -> list[PressureSample]:
    """The recording, sample-and-hold at TICK, repeated with monotonic counters. `minus_mb`
    takes a loaded voice model off every available figure."""
    rows = trace or TRACE
    span_s = rows[-1][0] - rows[0][0] + 6.0
    out: list[PressureSample] = []
    po_step = rows[-1][3] - rows[0][3] + 1
    so_step = rows[-1][4] - rows[0][4] + 1
    for r in range(repeats):
        i = 0
        for k in range(round(span_s / TICK)):
            t = rows[0][0] + k * TICK
            while i + 1 < len(rows) and rows[i + 1][0] <= t:
                i += 1
            _, avail, comp, po, so, swap = rows[i]
            s = PressureSample(
                pressure_level=2,
                compressor_mb=comp,
                pageouts=po + r * po_step,
                swapouts=so + r * so_step,
                swap_used_mb=swap,
                free_mb=avail - minus_mb,
            )
            out.append(dataclasses.replace(s, **over))  # type: ignore[arg-type]
    return out


def replay(policy: GovernorPolicy, seq: list[PressureSample]) -> tuple[Governor, list[Level]]:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock, policy)
    levels: list[Level] = []
    for s in seq:
        gov.observe(s)
        levels.append(gov.level)
        clock.advance(TICK)
    return gov, levels


def test_the_recorded_vm_stat_gives_the_governor_figure_under_the_old_l2_band() -> None:
    avail = parse_available_mb(VM_STAT_LOADED)
    assert math.isclose(avail, (6821 + 48731 + 1245 + 34) * 16384 / (1024 * 1024), rel_tol=1e-6)
    assert (
        FIRST_CAL.l2_free_mb
        >= avail
        > GovernorPolicy().l2_free_mb + GovernorPolicy().free_release_margin_mb
    )


def test_the_old_calibration_held_the_recorded_steady_state_at_l2() -> None:
    _, levels = replay(FIRST_CAL, samples(4))
    assert max(levels) == Level.L2 and levels[-1] == Level.L2


def test_the_recorded_steady_state_with_its_burst_sits_at_l1() -> None:
    gov, levels = replay(GovernorPolicy(), samples(4))
    assert max(levels) == Level.L1 and levels[-1] == Level.L1
    assert gov.pressure2_samples == len(levels), "kernel warn on every sample, never a signal"
    assert gov.snapshot()["reasons"] == ["free_l1"]


def test_voice_model_loaded_over_the_settled_steady_state_sits_at_l1() -> None:
    settled = TRACE[14:]  # about four minutes in: 818-870 MB, no burst
    _, levels = replay(GovernorPolicy(), samples(4, minus_mb=VOICE_MB, trace=settled))
    assert max(levels) == Level.L1 and levels[-1] == Level.L1


def test_voice_model_loaded_through_the_burst_stays_l1() -> None:
    # the burst's 677 MB less the voice model is under l3 (600) for one 18 s row and under l2
    # for 36 s: shorter than free_latch_s (45 s) and up_after_s (60 s), so nothing latches or rises
    _, levels = replay(GovernorPolicy(), samples(4, minus_mb=VOICE_MB))
    assert max(levels) == Level.L1 and levels[-1] == Level.L1
    _, old = replay(GovernorPolicy(free_latch_s=0.0), samples(1, minus_mb=VOICE_MB))
    assert old[-1] == Level.L3, "latched at once, the margin held L3"


def test_kernel_warn_alone_never_raises_the_level() -> None:
    _, levels = replay(GovernorPolicy(), [PressureSample(pressure_level=2, free_mb=3000.0)] * 600)
    assert set(levels) == {Level.L0}


def test_kernel_critical_over_the_recorded_steady_state_is_still_l3() -> None:
    _, levels = replay(GovernorPolicy(), samples(1, pressure_level=4))
    assert levels[-1] == Level.L3
    assert levels.index(Level.L3) * TICK <= 62.0


def test_free_memory_at_the_unchanged_l3_band_is_still_l3() -> None:
    assert GovernorPolicy().l3_free_mb == 600 and GovernorCfg().l3_free_mb == 600
    _, levels = replay(GovernorPolicy(), samples(1, free_mb=600.0))
    assert levels[-1] == Level.L3


def test_free_memory_under_the_new_l2_band_still_leans_to_l2() -> None:
    _, levels = replay(GovernorPolicy(), samples(1, free_mb=640.0))
    assert levels[-1] == Level.L2


def test_swap_filling_after_a_boot_is_still_l3() -> None:
    # a boot: swap 0 -> 844 MB in four minutes (the local model mapping in); the 500 MB/h rule
    # is unchanged, so it is L3 from the tenth minute until the fill leaves the 1 h window
    seq = [
        PressureSample(
            pressure_level=2, swap_used_mb=min(844.0, k * TICK * 844.0 / 240.0), free_mb=850.0
        )
        for k in range(round(700 / TICK))
    ]
    _, levels = replay(GovernorPolicy(), seq)
    assert levels[-1] == Level.L3
    assert levels.index(Level.L3) * TICK >= 600.0


def test_only_l2_free_and_compressor_growth_moved() -> None:
    new, old = dataclasses.asdict(GovernorPolicy()), dataclasses.asdict(FIRST_CAL)
    assert {k for k in new if new[k] != old[k]} == {"l2_free_mb", "compressor_growth_mb"}
    assert (new["l2_free_mb"], new["compressor_growth_mb"]) == (650, 600.0)
    assert GovernorPolicy.from_config(GovernorCfg()) == GovernorPolicy()
