"""The governor's L3 shedder for llama-server (aibrain.core.llm_shed).

launchctl is a recording fake; the governor runs on a ManualClock with real policy defaults.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from aibrain.core.clock import ManualClock
from aibrain.core.governor import Governor, Level
from aibrain.core.llm_shed import (
    LAUNCHCTL,
    SHED_FLAG,
    LlamaShedder,
    is_shed,
    register_llm_shedder,
)
from aibrain.core.pressure import PressureSample, Thermal, UsageState

TICK_S = 2.0


class Rec:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, argv: object, timeout: float) -> tuple[int, str]:
        assert isinstance(argv, tuple)
        self.calls.append(tuple(str(a) for a in argv))  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        return 0, ""


def test_shed_writes_the_flag_then_terms_the_job(tmp_path: Path) -> None:
    rec = Rec()
    s = LlamaShedder(tmp_path / "state", uid=501, runner=rec)
    assert s.name == "llm" and s.min_level == 3 and s.est_mb == 0.0
    s.shed()
    assert is_shed(tmp_path / "state")
    assert (tmp_path / "state" / SHED_FLAG).read_text(encoding="utf-8") == "governor L3\n"
    assert rec.calls == [(LAUNCHCTL, "kill", "SIGTERM", "gui/501/dev.aibrain.localmodel")]
    s.restore()
    assert not is_shed(tmp_path / "state")
    assert rec.calls[-1] == (LAUNCHCTL, "kickstart", "gui/501/dev.aibrain.localmodel")
    assert "-k" not in rec.calls[-1], "restore never kills a running job"
    s.restore()  # restore without a flag is harmless
    assert not is_shed(tmp_path / "state")


def _drive(gov: Governor, clock: ManualClock, seconds: float, **chg: object) -> None:
    sample = dataclasses.replace(PressureSample(), **chg)  # pyright: ignore[reportArgumentType]
    for _ in range(round(seconds / TICK_S)):
        clock.advance(TICK_S)
        gov.observe(sample)


def test_registered_shedder_acts_at_l3_only_and_restores_on_the_way_down(tmp_path: Path) -> None:
    clock = ManualClock(start_ns=1_000_000_000)
    gov = Governor(clock)
    gov.observe(PressureSample())
    rec = Rec()
    state = tmp_path / "state"
    shedder = register_llm_shedder(gov, state, uid=501, runner=rec)
    assert gov.ranked_shedders() == [shedder]
    _drive(gov, clock, 70, usage=UsageState.AMBER)
    assert gov.level == Level.L1 and rec.calls == [] and not is_shed(state)
    _drive(gov, clock, 300, pressure_level=1)
    _drive(gov, clock, 70, thermal=Thermal.SERIOUS)
    assert gov.level == Level.L2 and rec.calls == [] and not is_shed(state), "no shed at L1/L2"
    _drive(gov, clock, 70, pressure_level=4)
    assert gov.level == Level.L3 and is_shed(state)
    assert rec.calls == [(LAUNCHCTL, "kill", "SIGTERM", "gui/501/dev.aibrain.localmodel")]
    _drive(gov, clock, 130, pressure_level=1)
    assert gov.level == Level.L2
    assert is_shed(state) and len(rec.calls) == 1, "held MIN_SHED_S below L3 first"
    _drive(gov, clock, 300, pressure_level=1)
    assert not is_shed(state)
    assert rec.calls[-1] == (LAUNCHCTL, "kickstart", "gui/501/dev.aibrain.localmodel")
