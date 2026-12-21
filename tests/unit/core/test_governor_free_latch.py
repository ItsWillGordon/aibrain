"""A free-memory band latches (holds to its threshold + the 200 MB margin) only after
the figure has stayed in it for free_latch_s (45 s); it still signals at once.

Recorded on the 8 GB machine over three minutes, every 6 s, local model loaded, voice model
idle: available memory dipped under 795 MB (650 with the voice model's ~145 MB) in runs of up
to 36 s.
Before the latch window one such sample latched the band and the margin held L2/L3 for good.
"""

from __future__ import annotations

from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.governor import Governor, GovernorPolicy, Level
from aibrain.core.pressure import PressureSample

TICK = 2.0
START_NS = 1_000_000_000_000
VOICE_MB = 145.0
# (seconds from the start, available MB), the recording
DIPS: tuple[tuple[float, float], ...] = (
    (0, 861), (6, 727), (12, 793), (18, 821), (24, 825), (30, 786), (36, 736), (42, 717),
    (49, 739), (55, 891), (61, 902), (67, 780), (73, 717), (79, 722), (85, 691), (91, 727),
    (97, 751), (103, 801), (109, 805), (116, 862), (122, 762), (128, 767), (134, 736),
    (140, 848), (146, 853), (152, 735), (158, 933), (164, 901), (170, 900), (176, 884),
    (183, 889),
)  # fmt: skip


def dips(minus_mb: float, repeats: int = 4) -> list[float]:
    """The recording, sample-and-hold every TICK, less `minus_mb`, repeated."""
    out: list[float] = []
    span = DIPS[-1][0] + 6.0
    for _ in range(repeats):
        i = 0
        for k in range(round(span / TICK)):
            while i + 1 < len(DIPS) and DIPS[i + 1][0] <= k * TICK:
                i += 1
            out.append(DIPS[i][1] - minus_mb)
    return out


def levels_of(free: list[float], policy: GovernorPolicy | None = None) -> list[Level]:
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock, policy)
    out: list[Level] = []
    for f in free:
        gov.observe(PressureSample(pressure_level=2, free_mb=f))
        out.append(gov.level)
        clock.advance(TICK)
    return out


def test_the_recorded_dips_with_the_tts_worker_resident_stay_l1() -> None:
    assert min(dips(VOICE_MB)) == 546.0  # under l3 (600) and l2 (650) at times
    assert max(levels_of(dips(VOICE_MB))) == Level.L1


def test_without_the_latch_window_the_dips_held_l2_or_l3() -> None:
    assert max(levels_of(dips(VOICE_MB), GovernorPolicy(free_latch_s=0.0))) >= Level.L2


def test_a_single_sample_dip_does_not_latch() -> None:
    free = [850.0] * 40 + [550.0] + [700.0] * 200  # one 2 s sample under l3, then inside l3+200
    assert max(levels_of(free)) == Level.L1


def test_a_sustained_drop_to_l3_reaches_l3_as_fast_as_before() -> None:
    free = [850.0] * 40 + [590.0] * 40
    levels = levels_of(free)
    assert levels.index(Level.L3) - 40 <= round(62 / TICK)  # up_after_s, no extra delay
    old = levels_of(free, GovernorPolicy(free_latch_s=0.0))
    assert levels.index(Level.L3) == old.index(Level.L3)


def test_a_sustained_drop_latches_and_the_margin_still_holds() -> None:
    free = [850.0] * 40 + [590.0] * 40 + [750.0] * 200  # back inside 600 + 200
    assert levels_of(free)[-1] == Level.L3
    free = [850.0] * 40 + [630.0] * 40 + [800.0] * 200  # l2 band, back inside 650 + 200
    assert levels_of(free)[-1] == Level.L2


def test_a_drop_of_about_the_latch_window_does_not_latch() -> None:
    assert GovernorPolicy().free_latch_s == 45.0
    free = [850.0] * 40 + [590.0] * 22 + [750.0] * 200  # 42 s in the band
    assert max(levels_of(free)) == Level.L1
    free = [850.0] * 40 + [590.0] * 24 + [750.0] * 200  # 46 s
    assert levels_of(free)[-1] == Level.L3  # latched: held until over 800


def test_the_latch_window_is_a_config_field() -> None:
    assert GovernorPolicy().free_latch_s == 45.0 == GovernorCfg().free_latch_s
    assert GovernorPolicy.from_config(GovernorCfg(free_latch_s=0.0)).free_latch_s == 0.0
    assert GovernorPolicy().free_latch_s < GovernorPolicy().up_after_s


# ---- a sawtooth must not dodge the latch (pause zone + duty rule) ----------------


def saw(
    low: float, low_s: float, high: float, high_s: float, total_s: float = 400.0
) -> list[float]:
    """`low` for `low_s`, then `high` for `high_s`, repeated, after 80 s at 850, every TICK."""
    out = [850.0] * 40
    period = [low] * round(low_s / TICK) + [high] * round(high_s / TICK)
    while len(out) < 40 + total_s / TICK:
        out.extend(period)
    return out


def first_at(levels: list[Level], level: Level) -> float:
    return (levels.index(level) - 40) * TICK  # seconds after the drop began


def test_a_sawtooth_just_over_l3_reaches_l3() -> None:
    levels = levels_of(saw(590.0, 40.0, 610.0, 6.0))  # 610: inside the 25 MB pause zone
    assert 80.0 <= first_at(levels, Level.L3) <= 200.0 and levels[-1] == Level.L3


def test_jitter_across_l3_reaches_l3() -> None:
    levels = levels_of(saw(595.0, 2.0, 605.0, 2.0))
    assert first_at(levels, Level.L3) <= 200.0 and levels[-1] == Level.L3


def test_a_sawtooth_well_over_l3_latches_by_its_duty() -> None:
    levels = levels_of(saw(550.0, 40.0, 700.0, 6.0))  # 700 resets the timer; 87 % duty
    assert first_at(levels, Level.L3) <= 200.0 and levels[-1] == Level.L3


def test_a_sawtooth_on_l2_reaches_l2() -> None:
    levels = levels_of(saw(620.0, 40.0, 660.0, 6.0))
    assert first_at(levels, Level.L2) <= 200.0
    assert levels[-1] == Level.L2 and max(levels) == Level.L2


def test_the_recorded_dips_stay_under_the_duty_share() -> None:
    gov = Governor(ManualClock(start_ns=START_NS))
    clock = gov._clock  # pyright: ignore[reportPrivateUsage]
    worst = {2: 0.0, 3: 0.0}
    for f in dips(VOICE_MB):
        gov.observe(PressureSample(pressure_level=2, free_mb=f))
        for k, lim in ((2, 650.0), (3, 600.0)):
            worst[k] = max(worst[k], gov._free_duty(clock.monotonic_ns(), lim))  # pyright: ignore[reportPrivateUsage]
        assert isinstance(clock, ManualClock)
        clock.advance(TICK)
    assert worst[2] < 0.6 and worst[3] < 0.4  # under free_duty_frac 0.7 with room
    assert gov.level == Level.L1


def test_a_missing_figure_mid_dip_resets_the_timers_and_does_not_latch() -> None:
    free: list[float | None] = [850.0] * 40 + [590.0] * 20 + [None] + [590.0] * 20
    free += [750.0] * 200  # inside 600 + 200: a latched band would hold L3
    clock = ManualClock(start_ns=START_NS)
    gov = Governor(clock)
    seen: list[Level] = []
    for f in free:
        gov.observe(PressureSample(pressure_level=2, free_mb=f))
        seen.append(gov.level)
        clock.advance(TICK)
    assert max(seen) == Level.L1
    without = [f for f in free if f is not None]  # the same run without the gap does latch
    assert levels_of([float(f) for f in without])[-1] == Level.L3


def test_latch_must_come_before_the_rise_in_config() -> None:
    try:
        GovernorCfg(free_latch_s=60.0, up_after_s=60.0)
    except ValueError as exc:
        assert "free_latch_s" in str(exc)
    else:
        raise AssertionError("free_latch_s >= up_after_s was accepted")
    cfg = GovernorCfg()
    assert (cfg.free_pause_mb, cfg.free_duty_window_s, cfg.free_duty_frac) == (10, 180.0, 0.7)
    assert GovernorPolicy.from_config(cfg) == GovernorPolicy()
