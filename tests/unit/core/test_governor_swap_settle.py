"""The boot settle window for the swap and compressor growth rules.

Replays one recorded boot of the 8 GB machine (the supervisor's metrics, one row a minute):
with the local model loaded, swap went 0 -> 909 MB by +4.7 min and stayed 808-845 MB, and
the compressor 447 -> 1751 MB by +1.6 min. Before the settle window that one-off fill held
swap_growth (L3) for an hour. Free memory was not recorded during the fill; the rows use 850 MB,
the settled median of a recording taken ten minutes later. Real exhaustion still reaches L3.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import unittest

from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.governor import Governor, GovernorPolicy, Level
from aibrain.core.pressure import PressureSample, SystemPressureSource

TICK = 2.0
START_NS = 1_000_000_000_000
FREE_MB = 850.0
# (uptime s, compressor MB, swap used MB, kernel pressure level): the metrics after the boot
BOOT: tuple[tuple[float, float, float, int], ...] = (
    (37, 446.86, 0.0, 1),
    (97, 1751.41, 566.0, 2),
    (158, 1579.91, 703.69, 2),
    (218, 1786.83, 679.69, 2),
    (280, 1480.41, 908.88, 2),
    (340, 1571.89, 844.88, 2),
    (400, 1544.41, 844.19, 2),
    (462, 1594.33, 844.19, 2),
    (522, 1547.75, 844.19, 2),
    (583, 1535.11, 844.19, 2),
    (643, 1535.92, 844.19, 2),
    (703, 1514.91, 844.19, 2),
    (764, 1540.31, 836.19, 2),
    (824, 1850.69, 807.94, 2),
    (886, 1654.0, 819.62, 2),
    (946, 1659.31, 819.62, 2),
)


def boot(until_s: float, *, uptime: bool = True, **over: object) -> list[PressureSample]:
    """The boot rows, sample-and-hold every TICK from +37 s to `until_s` (the last row held)."""
    out: list[PressureSample] = []
    i = 0
    t = BOOT[0][0]
    while t <= until_s:
        while i + 1 < len(BOOT) and BOOT[i + 1][0] <= t:
            i += 1
        _, comp, swap, level = BOOT[i]
        s = PressureSample(
            pressure_level=level,
            compressor_mb=comp,
            swap_used_mb=swap,
            free_mb=FREE_MB,
            uptime_s=t if uptime else None,
        )
        out.append(dataclasses.replace(s, **over))  # type: ignore[arg-type]
        t += TICK
    return out


def runaway(
    start_s: float, seconds: float, mb_per_h: float, free_mb: float
) -> list[PressureSample]:
    """After the boot: swap grows `mb_per_h` from the settled 819.62 MB."""
    return [
        PressureSample(
            pressure_level=2,
            compressor_mb=1659.31,
            swap_used_mb=819.62 + mb_per_h * k * TICK / 3600.0,
            free_mb=free_mb,
            uptime_s=start_s + k * TICK,
        )
        for k in range(round(seconds / TICK))
    ]


def replay(seq: list[PressureSample], policy: GovernorPolicy | None = None) -> list[Governor]:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock, policy)
    for s in seq:
        gov.observe(s)
        clock.advance(TICK)
    return [gov]


def levels_of(seq: list[PressureSample], policy: GovernorPolicy | None = None) -> list[Level]:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock, policy)
    out: list[Level] = []
    for s in seq:
        gov.observe(s)
        out.append(gov.level)
        clock.advance(TICK)
    return out


def test_the_boot_fill_no_longer_reaches_l3_or_l2() -> None:
    levels = levels_of(boot(4000.0))
    assert max(levels) == Level.L1  # free 850 is the L1 band; no growth signal at all


def test_without_the_settle_window_the_boot_fill_held_l3() -> None:
    levels = levels_of(boot(4000.0), GovernorPolicy(swap_settle_s=0.0))
    first = levels.index(Level.L3)
    assert BOOT[0][0] + first * TICK >= 600.0  # swap_min_span_s
    assert levels[round(3000 / TICK)] == Level.L3, "still L3 50 min after the boot"


def test_an_unknown_uptime_keeps_the_rule_as_before() -> None:
    assert Level.L3 in levels_of(boot(1500.0, uptime=False))


def test_a_swap_runaway_after_the_settle_window_with_low_free_reaches_l3() -> None:
    seq = boot(1000.0) + runaway(1002.0, 1800.0, 1200.0, free_mb=620.0)
    gov = replay(seq)[0]
    assert gov.level == Level.L3 and "swap_growth" in gov.snapshot()["reasons"]


def test_a_swap_runaway_after_the_settle_window_with_normal_free_reaches_l3() -> None:
    seq = boot(1000.0) + runaway(1002.0, 1800.0, 1200.0, free_mb=FREE_MB)
    gov = replay(seq)[0]
    assert gov.level == Level.L3 and "swap_growth" in gov.snapshot()["reasons"]


def test_a_supervisor_restart_long_after_boot_is_not_a_settle_window() -> None:
    seq = runaway(30_000.0, 1800.0, 1200.0, free_mb=FREE_MB)
    assert levels_of(seq)[-1] == Level.L3


def test_kernel_critical_during_the_settle_window_is_l3() -> None:
    levels = levels_of(boot(300.0, pressure_level=4))
    assert levels[-1] == Level.L3 and levels.index(Level.L3) * TICK <= 62.0


def test_free_memory_at_l3_during_the_settle_window_is_l3() -> None:
    assert levels_of(boot(300.0, free_mb=590.0))[-1] == Level.L3


def test_compressor_growth_after_the_settle_window_still_counts() -> None:
    seq = boot(1000.0) + [
        dataclasses.replace(s, compressor_mb=1659.31 + 700.0)
        for s in runaway(1002.0, 120.0, 0.0, free_mb=FREE_MB)
    ]
    gov = replay(seq)[0]
    # at L1 (free 850) the growth persists 60 s, so it leans to L2 as before
    assert gov.level == Level.L2 and "compressor_growth" in gov.snapshot()["reasons"]


def test_the_settle_window_is_a_config_field() -> None:
    assert GovernorPolicy().swap_settle_s == 900.0 == GovernorCfg().swap_settle_s
    assert GovernorPolicy.from_config(GovernorCfg(swap_settle_s=0.0)).swap_settle_s == 0.0


class _Runner:
    def __call__(self, argv: object) -> str:
        del argv
        raise OSError("not used")


def test_the_source_reports_uptime_from_the_boot_time() -> None:
    src = SystemPressureSource(_Runner(), boot_reader=lambda: 1000.0, wall=lambda: 1900.5)
    assert src._uptime_s() == 900.5  # pyright: ignore[reportPrivateUsage]


def test_an_unreadable_boot_time_is_unknown_uptime() -> None:
    def broken() -> float:
        raise OSError("sysctl failed")

    src = SystemPressureSource(_Runner(), boot_reader=broken, wall=lambda: 1.0)
    assert src._uptime_s() is None  # pyright: ignore[reportPrivateUsage]
    assert SystemPressureSource(_Runner(), boot_reader=None)._uptime_s() is None  # pyright: ignore[reportPrivateUsage]
    future = SystemPressureSource(_Runner(), boot_reader=lambda: 5.0, wall=lambda: 1.0)
    assert future._uptime_s() is None  # pyright: ignore[reportPrivateUsage]


def test_the_live_boot_time_is_in_the_past() -> None:
    if sys.platform != "darwin":
        raise unittest.SkipTest("kern.boottime is macOS")
    import time

    from aibrain.core.pressure import sysctl_boot_time

    assert 0 < sysctl_boot_time() < time.time()


def _boot_runaway(mb_per_h: float, until_s: float) -> list[PressureSample]:
    """Swap grows `mb_per_h` from boot+60 s, free memory held at 800 MB."""
    out: list[PressureSample] = []
    t = 60.0
    while t <= until_s:
        swap = mb_per_h * (t - 60.0) / 3600.0
        out.append(PressureSample(pressure_level=2, swap_used_mb=swap, free_mb=800.0, uptime_s=t))
        t += TICK
    return out


def test_a_runaway_from_boot_is_seen_from_the_settle_point() -> None:
    for mb_per_h, by_s in ((3600.0, 1100.0), (1200.0, 1250.0)):
        levels = levels_of(_boot_runaway(mb_per_h, 1500.0))
        first = 60.0 + levels.index(Level.L3) * TICK
        assert 900.0 < first <= by_s  # growth since 900 s over 83 MB, then up_after_s (60 s)


def test_flat_swap_after_the_settle_point_raises_nothing() -> None:
    assert max(levels_of(_boot_runaway(0.0, 1600.0))) == Level.L1


class _Count(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.n += "boot time unreadable" in record.getMessage()


def test_an_unreadable_boot_time_is_logged_once_per_process() -> None:
    import aibrain.core.pressure as pressure

    def broken() -> float:
        raise OSError("sysctl failed")

    log = logging.getLogger("aibrain.core.pressure")
    h = _Count()
    log.addHandler(h)
    saved = pressure._boot_warned[0]  # pyright: ignore[reportPrivateUsage]
    pressure._boot_warned[0] = False  # pyright: ignore[reportPrivateUsage]
    try:
        for _ in range(5):
            src = SystemPressureSource(_Runner(), boot_reader=broken, wall=lambda: 1.0)
            assert src._uptime_s() is None  # pyright: ignore[reportPrivateUsage]
        assert h.n == 1
    finally:
        log.removeHandler(h)
        pressure._boot_warned[0] = saved  # pyright: ignore[reportPrivateUsage]


def test_swap_jitter_and_a_small_step_after_the_settle_point_stay_l1() -> None:
    # the 83 MB floor is what keeps these quiet (a floor of 0 fires on them)
    flat = _boot_runaway(0.0, 2000.0)
    jitter = [
        dataclasses.replace(
            s,
            swap_used_mb=(20.0 if k % 2 else 0.0)
            + (60.0 if s.uptime_s and s.uptime_s >= 950 else 0.0),
        )
        for k, s in enumerate(flat)
    ]
    assert max(levels_of(jitter)) == Level.L1
    assert max(levels_of(_boot_runaway(0.0, 1600.0))) == Level.L1
