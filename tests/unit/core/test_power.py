"""Power parsers and the on-battery monitor.

The AC `pmset -g batt` shape is a recorded file under fixtures/. The discharging, no-battery and
assertions shapes are constructed from the documented pmset format and are marked as constructed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from aibrain.core.clock import ManualClock
from aibrain.core.power import (
    ASSERTIONS_ARGV,
    BATT_ARGV,
    PowerMonitor,
    PowerState,
    SystemPowerReader,
    caffeinate_assertion_present,
    parse_assertions,
    parse_pmset_batt,
)
from aibrain.core.pressure import ParseError

HEALTHY = Path(__file__).resolve().parent / "fixtures"

BATT_DISCHARGING = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=example)\t87%; discharging; 3:12 remaining present: true
"""
BATT_CHARGING = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=example)\t54%; charging; 1:05 remaining present: true
"""
BATT_NO_BATTERY = "Now drawing from 'AC Power'\n"
ASSERTIONS_WITH_CAFFEINATE = """2026-01-01 09:00:00 +0000
Assertion status system-wide:
   BackgroundTask                 0
   PreventUserIdleSystemSleep     1
   PreventSystemSleep             0
Listed by owning process:
   pid 4242(caffeinate): [0x0000000000000001] 01:23:45 PreventUserIdleSystemSleep named: "caff"
\tTimeout will fire in 3600 secs Action=TimeoutActionRelease
   pid 99(powerd): [0x0000000000000002] 02:00:00 PreventUserIdleDisplaySleep named: "example"
"""
ASSERTIONS_OTHER_HOLDER = """Assertion status system-wide:
   PreventUserIdleSystemSleep     1
Listed by owning process:
   pid 77(example-app): [0x0000000000000003] 00:10:00 PreventUserIdleSystemSleep named: "example"
"""
ASSERTIONS_NONE = """Assertion status system-wide:
   PreventUserIdleSystemSleep     0
No assertions.
"""


def test_batt_recorded_ac_fixture() -> None:
    st = parse_pmset_batt((HEALTHY / "pmset_g_batt.txt").read_text())
    assert st == PowerState(on_battery=False, battery_pct=100, charge_state="charged")


def test_batt_discharging_charging_and_no_battery() -> None:
    d = parse_pmset_batt(BATT_DISCHARGING)
    assert (d.on_battery, d.battery_pct, d.charge_state) == (True, 87, "discharging")
    c = parse_pmset_batt(BATT_CHARGING)
    assert (c.on_battery, c.battery_pct, c.charge_state) == (False, 54, "charging")
    n = parse_pmset_batt(BATT_NO_BATTERY)
    assert (n.on_battery, n.battery_pct, n.charge_state) == (False, None, "")


@pytest.mark.parametrize("text", ["", "garbage", " -InternalBattery-0\t80%; charged;"])
def test_batt_without_source_line(text: str) -> None:
    with pytest.raises(ParseError):
        parse_pmset_batt(text)


def test_batt_percentage_out_of_range() -> None:
    bad = (
        "Now drawing from 'Battery Power'\n -InternalBattery-0\t150%; discharging; 1:00 remaining\n"
    )
    with pytest.raises(ParseError):
        parse_pmset_batt(bad)


def test_assertions_caffeinate_holder() -> None:
    st = parse_assertions(ASSERTIONS_WITH_CAFFEINATE)
    assert st.system_wide_count == 1
    assert [(h.pid, h.process) for h in st.holders] == [(4242, "caffeinate")]
    assert caffeinate_assertion_present(st)


def test_assertions_other_holder_and_none_are_not_caffeinate() -> None:
    other = parse_assertions(ASSERTIONS_OTHER_HOLDER)
    assert other.system_wide_count == 1 and len(other.holders) == 1
    assert not caffeinate_assertion_present(other)
    assert caffeinate_assertion_present(other, process="example-app")
    none = parse_assertions(ASSERTIONS_NONE)
    assert none.system_wide_count == 0 and none.holders == ()
    assert not caffeinate_assertion_present(none)


def test_assertions_garbage() -> None:
    with pytest.raises(ParseError):
        parse_assertions("nothing useful")


def _state(on_battery: bool) -> PowerState:
    return PowerState(on_battery, 80 if on_battery else 100, "discharging" if on_battery else "ok")


def test_monitor_ac_is_zero_and_never_lean() -> None:
    clock = ManualClock()
    mon = PowerMonitor(clock)
    mon.update(_state(False))
    clock.advance(10_000)
    assert mon.on_battery_s == 0.0
    assert not mon.lean and not mon.take_notice()


def test_monitor_lean_only_after_ten_minutes_and_one_notice() -> None:
    clock = ManualClock()
    mon = PowerMonitor(clock)
    mon.update(_state(True))
    clock.advance(599)
    mon.update(_state(True))  # repeated reads must not restart the timer
    assert mon.on_battery_s == pytest.approx(599.0)
    assert not mon.lean and not mon.take_notice()
    clock.advance(2)
    assert mon.lean
    assert mon.take_notice() is True
    assert mon.take_notice() is False
    clock.advance(3600)
    assert mon.lean and mon.take_notice() is False


def test_monitor_exactly_at_limit_is_not_yet_lean() -> None:
    clock = ManualClock()
    mon = PowerMonitor(clock)
    mon.update(_state(True))
    clock.advance(600)
    assert not mon.lean


def test_monitor_ac_resets_episode_and_next_episode_notifies_again() -> None:
    clock = ManualClock()
    mon = PowerMonitor(clock)
    mon.update(_state(True))
    clock.advance(700)
    assert mon.take_notice()
    mon.update(_state(False))
    assert mon.on_battery_s == 0.0 and not mon.lean
    mon.update(_state(True))
    clock.advance(100)
    assert not mon.lean and not mon.take_notice()
    clock.advance(600)
    assert mon.take_notice()


class _Runner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, argv: Sequence[str]) -> str:
        key = tuple(argv)
        self.calls.append(key)
        if key == BATT_ARGV:
            return BATT_DISCHARGING
        if key == ASSERTIONS_ARGV:
            return ASSERTIONS_WITH_CAFFEINATE
        raise AssertionError(f"unexpected command {key}")


def test_reader_runs_read_only_queries() -> None:
    runner = _Runner()
    reader = SystemPowerReader(runner)
    assert reader.read_state().on_battery is True
    assert reader.caffeinate_ok() is True
    assert runner.calls == [BATT_ARGV, ASSERTIONS_ARGV]
    for argv in runner.calls:
        assert argv[0].startswith("/") and argv[1] == "-g", "absolute path, query flag only"
