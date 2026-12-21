"""Pressure parsers, sources and the scripted fake.

Fixtures: VM_STAT, SWAPUSAGE and LEVEL are real output captured on the 8 GB machine this runs on;
the therm and swap shapes of a healthy Mac come from the recorded files under fixtures/.
Output shapes that only appear under load (CPU_Speed_Limit below 100) are constructed from the
documented pmset format and marked as such.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from aibrain.core.pressure import (
    SWAPUSAGE_ARGV,
    THERM_ARGV,
    VM_STAT_ARGV,
    ParseError,
    PressureSample,
    ScriptedPressureSource,
    SystemPressureSource,
    Thermal,
    parse_pmset_therm,
    parse_pressure_level,
    parse_swapusage,
    parse_vm_stat,
    run_command,
    sysctl_pressure_level,
)

HEALTHY = Path(__file__).resolve().parent / "fixtures"

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4029.
Pages active:                                 124913.
Pages inactive:                               121082.
Pages speculative:                              2738.
Pages throttled:                                   0.
Pages wired down:                              92134.
Pages purgeable:                                 373.
"Translation faults":                     2275232618.
Pages copy-on-write:                       247563106.
Pages zero filled:                        1092982898.
Pages reactivated:                          59650869.
Pages purged:                                3165710.
File-backed pages:                             92976.
Anonymous pages:                              155757.
Pages stored in compressor:                   283884.
Pages occupied by compressor:                 143765.
Decompressions:                             45026168.
Compressions:                               50107331.
Pageins:                                    60693014.
Pageouts:                                      19252.
Swapins:                                      149271.
Swapouts:                                     197820.
"""
SWAPUSAGE = "total = 2048.00M  used = 330.38M  free = 1717.62M  (encrypted)\n"
LEVEL = "1\n"
# Constructed from the documented format (a CPU limit appears only under thermal load).
THERM_LIMITED = """Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
CPU_Scheduler_Limit \t= 100
CPU_Available_CPUs \t= 8
CPU_Speed_Limit \t= {limit}
"""


def test_vm_stat_real_output() -> None:
    vm = parse_vm_stat(VM_STAT)
    assert vm.page_size == 16384
    assert vm.compressor_pages == 143765
    assert vm.pageouts == 19252
    assert vm.swapouts == 197820
    assert vm.compressor_mb == pytest.approx(143765 * 16384 / 1048576)


def test_vm_stat_never_keys_on_free_pages() -> None:
    no_free = "\n".join(
        ln for ln in VM_STAT.splitlines() if not ln.startswith(("Pages free", "Pages speculative"))
    )
    assert parse_vm_stat(no_free) == parse_vm_stat(VM_STAT)


def test_vm_stat_intel_page_size_and_shuffled_order() -> None:
    lines = VM_STAT.replace("16384", "4096").splitlines()
    shuffled = "\n".join([lines[0], *reversed(lines[1:])])
    vm = parse_vm_stat(shuffled)
    assert vm.page_size == 4096
    assert vm.compressor_mb == pytest.approx(143765 * 4096 / 1048576)


@pytest.mark.parametrize("field", ["Pages occupied by compressor", "Pageouts", "Swapouts"])
def test_vm_stat_missing_required_field(field: str) -> None:
    text = "\n".join(ln for ln in VM_STAT.splitlines() if not ln.startswith(field + ":"))
    with pytest.raises(ParseError, match="field missing"):
        parse_vm_stat(text)


def test_vm_stat_no_header_or_garbage() -> None:
    with pytest.raises(ParseError):
        parse_vm_stat("\n".join(VM_STAT.splitlines()[1:]))
    with pytest.raises(ParseError):
        parse_vm_stat("")


def test_swapusage_real_and_variants() -> None:
    s = parse_swapusage(SWAPUSAGE)
    assert (s.total_mb, s.used_mb, s.free_mb, s.encrypted) == (2048.0, 330.38, 1717.62, True)
    prefixed = parse_swapusage("vm.swapusage: " + SWAPUSAGE)
    assert prefixed == s
    big = parse_swapusage("total = 2.00G  used = 1.50G  free = 0.50G")
    assert (big.total_mb, big.used_mb, big.encrypted) == (2048.0, 1536.0, False)


def test_swapusage_recorded_healthy_fixture() -> None:
    raw = HEALTHY / "sysctl_n_kern.boottime_vm.swapusage_kern.memorystatus_vm_pressure_level.txt"
    swap_line = next(ln for ln in raw.read_text().splitlines() if ln.startswith("total ="))
    assert parse_swapusage(swap_line).total_mb == 1024.0


def test_swapusage_garbage() -> None:
    for bad in ("", "total = x", "vm.swapusage: unknown"):
        with pytest.raises(ParseError):
            parse_swapusage(bad)


@pytest.mark.parametrize("text,expected", [(LEVEL, 1), ("2", 2), ("4\n", 4)])
def test_pressure_level_valid(text: str, expected: int) -> None:
    assert parse_pressure_level(text) == expected
    assert parse_pressure_level("kern.memorystatus_vm_pressure_level: " + text) == expected


@pytest.mark.parametrize("text", ["", "0", "3", "5", "x", "-1", "1.5"])
def test_pressure_level_invalid(text: str) -> None:
    with pytest.raises(ParseError):
        parse_pressure_level(text)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS sysctl")
def test_sysctl_pressure_level_live() -> None:
    assert sysctl_pressure_level() in (1, 2, 4)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS vm_stat")
def test_live_vm_stat_and_swapusage_parse() -> None:
    vm = parse_vm_stat(run_command(VM_STAT_ARGV))
    assert vm.page_size in (4096, 16384)
    assert vm.compressor_pages >= 0
    assert parse_swapusage(run_command(SWAPUSAGE_ARGV)).total_mb >= 0


def test_therm_recorded_nominal() -> None:
    assert parse_pmset_therm((HEALTHY / "pmset_g_therm.txt").read_text()) == Thermal.NOMINAL


@pytest.mark.parametrize(
    "limit,expected",
    [
        (100, Thermal.NOMINAL),
        (99, Thermal.FAIR),
        (80, Thermal.FAIR),
        (79, Thermal.SERIOUS),
        (50, Thermal.SERIOUS),
        (49, Thermal.CRITICAL),
        (0, Thermal.CRITICAL),
    ],
)
def test_therm_speed_limit_bands(limit: int, expected: Thermal) -> None:
    assert parse_pmset_therm(THERM_LIMITED.format(limit=limit)) == expected


def test_therm_unrecognised() -> None:
    with pytest.raises(ParseError):
        parse_pmset_therm("")


def test_run_command_nonzero_exit_raises() -> None:
    with pytest.raises(OSError, match="exited"):
        run_command(["/usr/bin/false"])


class _Runner:
    """Answers each command with recorded output, remembers the argv it was given."""

    def __init__(self, therm: str | Exception = "") -> None:
        self.calls: list[tuple[str, ...]] = []
        self.therm = therm

    def __call__(self, argv: Sequence[str]) -> str:
        key = tuple(argv)
        self.calls.append(key)
        if key == VM_STAT_ARGV:
            return VM_STAT
        if key == SWAPUSAGE_ARGV:
            return SWAPUSAGE
        if key == THERM_ARGV:
            if isinstance(self.therm, Exception):
                raise self.therm
            return self.therm
        raise AssertionError(f"unexpected command {key}")


def test_system_source_reads_every_input() -> None:
    runner = _Runner(therm=(HEALTHY / "pmset_g_therm.txt").read_text())
    src = SystemPressureSource(runner, level_reader=lambda: 2)
    s = src.read()
    assert s.pressure_level == 2
    assert s.pageouts == 19252 and s.swapouts == 197820
    assert s.swap_used_mb == pytest.approx(330.38)
    assert s.compressor_mb == pytest.approx(143765 * 16384 / 1048576)
    assert s.thermal == Thermal.NOMINAL
    for argv in runner.calls:
        assert argv[0].startswith("/"), "commands run by absolute path"
    assert [a for a in runner.calls if a[0].endswith("pmset")] == [THERM_ARGV]
    assert THERM_ARGV[1] == "-g", "pmset is only ever queried"


def test_system_source_host_push_beats_fallback() -> None:
    runner = _Runner(therm=THERM_LIMITED.format(limit=100))
    src = SystemPressureSource(runner, level_reader=lambda: 1)
    src.push_thermal(Thermal.SERIOUS)
    assert src.read().thermal == Thermal.SERIOUS
    assert THERM_ARGV not in runner.calls


@pytest.mark.parametrize(
    "therm",
    [ParseError("x"), OSError("x"), subprocess.TimeoutExpired("pmset", 3), "garbage"],
)
def test_system_source_thermal_fallback_failure_is_nominal(therm: str | Exception) -> None:
    src = SystemPressureSource(_Runner(therm=therm), level_reader=lambda: 1)
    assert src.read().thermal == Thermal.NOMINAL


def test_system_source_required_input_failure_raises() -> None:
    def broken(argv: Sequence[str]) -> str:
        raise OSError("vm_stat gone")

    with pytest.raises(OSError):
        SystemPressureSource(broken, level_reader=lambda: 1).read()


def test_scripted_source_plays_in_order_then_repeats_last() -> None:
    a, b = PressureSample(pressure_level=1), PressureSample(pressure_level=4)
    src = ScriptedPressureSource([a, b])
    assert [src.read().pressure_level for _ in range(4)] == [1, 4, 4, 4]


def test_scripted_source_set_and_change() -> None:
    src = ScriptedPressureSource()
    assert src.read() == PressureSample()
    src.change(pressure_level=2, pageouts=10)
    assert src.read().pressure_level == 2
    src.change(pageouts=20)
    got = src.read()
    assert (got.pressure_level, got.pageouts) == (2, 20)
    src.set(PressureSample(pressure_level=4))
    assert src.read().pressure_level == 4
