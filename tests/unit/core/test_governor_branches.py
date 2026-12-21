"""Branch coverage for `Governor._shed_for`: a shed with no `rss_probe`.

A Governor built without an rss_probe is a real configuration (the supervisor passes one only when
it can sum the shedders' processes). The shed still runs and is recorded; the shed book gets no
measurement because there is no RSS to subtract. Inputs are the PressureSample shape the sampler
produces (pressure level 4 held for 70 s, ticked every 5 s).
"""

from __future__ import annotations

import dataclasses

import pytest

from aibrain.core.clock import ManualClock
from aibrain.core.governor import Governor, Level, ShedBook
from aibrain.core.pressure import PressureSample

pytestmark = pytest.mark.unit

TICK = 5.0


class OneShedder:
    name = "llm"
    min_level = 1

    def __init__(self) -> None:
        self.events: list[str] = []

    @property
    def est_mb(self) -> float:
        return 0.0

    def shed(self) -> None:
        self.events.append("shed")

    def restore(self) -> None:
        self.events.append("restore")


def hold_pressure(gov: Governor, clock: ManualClock, seconds: float, level: int) -> None:
    s = PressureSample()
    gov.observe(s)
    s = dataclasses.replace(s, pressure_level=level)
    for _ in range(round(seconds / TICK)):
        clock.advance(TICK)
        gov.observe(s)


def test_a_shed_without_an_rss_probe_sheds_and_leaves_the_book_unchanged() -> None:
    clock = ManualClock(start_ns=1_000_000_000_000)
    book = ShedBook()
    gov = Governor(clock, book=book)  # no rss_probe
    shedder = OneShedder()
    gov.register(shedder)
    hold_pressure(gov, clock, 70, 4)
    assert gov.level == Level.L3
    assert shedder.events == ["shed"]
    assert gov.transitions[-1].shed == ("llm",)
    assert book.stats == {}  # no measurement: nothing recorded


def test_a_shed_with_an_rss_probe_records_the_measurement() -> None:
    mem = {"rss": 4000.0}
    clock = ManualClock(start_ns=1_000_000_000_000)
    gov = Governor(clock, rss_probe=lambda: mem["rss"])

    class Measured(OneShedder):
        def shed(self) -> None:
            super().shed()
            mem["rss"] -= 900.0

    gov.register(Measured())
    hold_pressure(gov, clock, 70, 4)
    assert gov.book.stats["llm"].est_mb == pytest.approx(900.0)
