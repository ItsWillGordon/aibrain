"""Memory, swap and thermal inputs for the core governor.

Pure parsers for `vm_stat`, `vm.swapusage` and `pmset -g therm` (tolerant regexes; parse_vm_stat
is never keyed on "free": its trusted signals are compressor-occupied pages and the pageout/swapout
counters). Available memory (free + inactive + speculative + purgeable pages) is a separate
function, `parse_available_mb`, because raw `Pages free` sits near zero on a healthy Mac.
Also a `PressureSource` protocol, the real source and a scripted fake for sim tests.
The parsers are tested on recorded command output (tests/unit/core/test_pressure.py).
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import logging
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

_log = logging.getLogger("aibrain.core.pressure")
_boot_warned = [False]  # the unreadable-boot-time warning is logged once per process

Runner = Callable[[Sequence[str]], str]


class ParseError(ValueError):
    """Command output did not have the expected shape."""


class Thermal(enum.IntEnum):
    """Mirrors NSProcessInfo.ThermalState."""

    NOMINAL = 0
    FAIR = 1
    SERIOUS = 2
    CRITICAL = 3


class UsageState(enum.Enum):
    """Hosted-model usage state published by the router (an input to the governor)."""

    GREEN = "GREEN"
    AMBER = "AMBER"
    RED = "RED"


@dataclasses.dataclass(frozen=True)
class VmStat:
    page_size: int
    compressor_pages: int  # "Pages occupied by compressor"
    pageouts: int  # cumulative since boot, pages
    swapouts: int  # cumulative since boot, pages

    @property
    def compressor_mb(self) -> float:
        return self.compressor_pages * self.page_size / (1024 * 1024)


@dataclasses.dataclass(frozen=True)
class SwapUsage:
    total_mb: float
    used_mb: float
    free_mb: float
    encrypted: bool


@dataclasses.dataclass(frozen=True)
class PressureSample:
    """One governor input. Counters are cumulative pages; the governor derives the rates."""

    pressure_level: int = 1  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical
    compressor_mb: float = 0.0
    pageouts: int = 0
    swapouts: int = 0
    swap_used_mb: float = 0.0
    thermal: Thermal = Thermal.NOMINAL
    on_battery_s: float = 0.0  # seconds the Mac has been on battery (0 on AC)
    rss_over_budget: bool = False  # a process is over budget even after a recycle
    usage: UsageState = UsageState.GREEN
    free_mb: float | None = None  # available memory in MB (parse_available_mb); None = unknown
    uptime_s: float | None = None  # seconds since boot (kern.boottime); None = unknown


class PressureSource(Protocol):
    def read(self) -> PressureSample: ...


_PAGE_SIZE_RE = re.compile(r"page size of\s+(\d+)\s+bytes", re.IGNORECASE)
_VM_LINE_RE = re.compile(r'^\s*"?([^":\n]+?)"?\s*:\s*(\d+)\.?\s*$', re.MULTILINE)
_AVAILABLE_PAGES_RE = re.compile(
    r"^Pages (free|inactive|speculative|purgeable):\s+(\d+)\.?\s*$", re.MULTILINE
)
_UNIT_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
_SWAP_RE = re.compile(
    r"total\s*=\s*([\d.]+)\s*([KMGT])\s+used\s*=\s*([\d.]+)\s*([KMGT])\s+free\s*=\s*([\d.]+)\s*([KMGT])",
    re.IGNORECASE,
)
_SPEED_LIMIT_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)", re.IGNORECASE)
_NO_WARNING_RE = re.compile(r"No thermal warning level has been recorded", re.IGNORECASE)


def parse_vm_stat(text: str) -> VmStat:
    """Parse `vm_stat`. Raises ParseError when a signal we rely on is missing."""
    m = _PAGE_SIZE_RE.search(text)
    if m is None:
        raise ParseError("vm_stat: page size not found")
    fields = {k.strip().lower(): int(v) for k, v in _VM_LINE_RE.findall(text)}
    try:
        return VmStat(
            page_size=int(m.group(1)),
            compressor_pages=fields["pages occupied by compressor"],
            pageouts=fields["pageouts"],
            swapouts=fields["swapouts"],
        )
    except KeyError as exc:
        raise ParseError(f"vm_stat: field missing: {exc.args[0]}") from None


def parse_available_mb(text: str) -> float:
    """Available memory in MB from `vm_stat`: free + inactive + speculative + purgeable pages.

    The one formula the governor and the calibration measurements share. A label that is absent
    counts as 0 pages; output with none of the four labels raises ParseError.
    """
    m = _PAGE_SIZE_RE.search(text)
    if m is None:
        raise ParseError("vm_stat: page size not found")
    pages = {k: int(v) for k, v in _AVAILABLE_PAGES_RE.findall(text)}
    if not pages:
        raise ParseError("vm_stat: no free/inactive/speculative/purgeable pages")
    return sum(pages.values()) * int(m.group(1)) / (1024 * 1024)


def parse_swapusage(text: str) -> SwapUsage:
    """Parse `sysctl vm.swapusage` (with or without the `vm.swapusage:` prefix)."""
    m = _SWAP_RE.search(text)
    if m is None:
        raise ParseError("swapusage: unrecognised output")
    total, tu, used, uu, free, fu = m.groups()
    return SwapUsage(
        total_mb=float(total) * _UNIT_MB[tu.upper()],
        used_mb=float(used) * _UNIT_MB[uu.upper()],
        free_mb=float(free) * _UNIT_MB[fu.upper()],
        encrypted="encrypted" in text.lower(),
    )


def parse_pressure_level(text: str) -> int:
    """Parse `sysctl kern.memorystatus_vm_pressure_level`; only 1, 2 and 4 exist."""
    tokens = text.strip().split()
    if not tokens or not tokens[-1].isdigit() or int(tokens[-1]) not in (1, 2, 4):
        raise ParseError(f"pressure level: unrecognised output {text.strip()[:40]!r}")
    return int(tokens[-1])


def parse_pmset_therm(text: str) -> Thermal:
    """Fallback thermal state from `pmset -g therm` when the helper app has not pushed one.

    Nominal output says no warning was recorded and has no CPU_Speed_Limit below 100. A limit
    below 100 maps (wide bands, calibrated later): >=80 fair, >=50 serious, else critical.
    """
    m = _SPEED_LIMIT_RE.search(text)
    if m is not None:
        limit = int(m.group(1))
        if limit >= 100:
            return Thermal.NOMINAL
        if limit >= 80:
            return Thermal.FAIR
        if limit >= 50:
            return Thermal.SERIOUS
        return Thermal.CRITICAL
    if _NO_WARNING_RE.search(text):
        return Thermal.NOMINAL
    raise ParseError("pmset therm: unrecognised output")


def sysctl_pressure_level() -> int:
    """Read kern.memorystatus_vm_pressure_level through ctypes sysctlbyname (macOS only)."""
    libc = ctypes.CDLL(None, use_errno=True)
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    rc = libc.sysctlbyname(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(value),
        ctypes.byref(size),
        None,
        ctypes.c_size_t(0),
    )
    if rc != 0:
        raise OSError(ctypes.get_errno(), "sysctlbyname kern.memorystatus_vm_pressure_level failed")
    return parse_pressure_level(str(value.value))


class _Timeval(ctypes.Structure):
    _fields_ = (("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_int32))


def sysctl_boot_time() -> float:
    """kern.boottime (wall-clock seconds) through ctypes sysctlbyname (macOS only)."""
    libc = ctypes.CDLL(None, use_errno=True)
    value = _Timeval()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    rc = libc.sysctlbyname(
        b"kern.boottime", ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)
    )
    if rc != 0 or value.tv_sec <= 0:
        raise OSError(ctypes.get_errno(), "sysctlbyname kern.boottime failed")
    return value.tv_sec + value.tv_usec / 1e6


def run_command(argv: Sequence[str]) -> str:
    """Run a read-only system command (no shell, absolute path, 3 s timeout)."""
    done = subprocess.run(  # noqa: S603 - fixed argv, never shell, never user text
        list(argv), capture_output=True, text=True, timeout=3.0, check=False
    )
    if done.returncode != 0:
        raise OSError(f"{argv[0]} exited {done.returncode}")
    return done.stdout


VM_STAT_ARGV = ("/usr/bin/vm_stat",)
SWAPUSAGE_ARGV = ("/usr/sbin/sysctl", "-n", "vm.swapusage")
THERM_ARGV = ("/usr/bin/pmset", "-g", "therm")


class SystemPressureSource:
    """Reads the live Mac. Thermal comes from the helper app, with the pmset fallback."""

    def __init__(
        self,
        runner: Runner = run_command,
        level_reader: Callable[[], int] = sysctl_pressure_level,
        boot_reader: Callable[[], float] | None = sysctl_boot_time,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._run = runner
        self._level = level_reader
        self._boot = boot_reader  # None: uptime unknown (the swap rule then counts from the start)
        self._wall = wall
        self._pushed: Thermal | None = None

    def _uptime_s(self) -> float | None:
        """Seconds since boot, or None when kern.boottime cannot be read (never raises)."""
        if self._boot is None:
            return None
        try:
            up = self._wall() - self._boot()
        except (OSError, ValueError, AttributeError) as exc:
            if not _boot_warned[0]:
                _boot_warned[0] = True
                _log.warning("boot time unreadable, swap settle window off: %s", exc)
            return None
        return up if up >= 0.0 else None

    def push_thermal(self, state: Thermal) -> None:
        """Called when the helper app reports an NSProcessInfo.thermalState change."""
        self._pushed = state

    def read_thermal(self) -> Thermal:
        if self._pushed is not None:
            return self._pushed
        try:
            return parse_pmset_therm(self._run(THERM_ARGV))
        except (ParseError, OSError, subprocess.SubprocessError) as exc:
            _log.warning("thermal fallback failed: %s", exc)
            return Thermal.NOMINAL

    def read(self) -> PressureSample:
        """Raises ParseError/OSError when a required input is unreadable (the caller skips)."""
        vm_text = self._run(VM_STAT_ARGV)
        vm = parse_vm_stat(vm_text)
        swap = parse_swapusage(self._run(SWAPUSAGE_ARGV))
        try:
            free_mb: float | None = parse_available_mb(vm_text)
        except ParseError as exc:
            _log.warning("available memory unreadable, no free-memory signal: %s", exc)
            free_mb = None
        return PressureSample(
            pressure_level=self._level(),
            compressor_mb=vm.compressor_mb,
            pageouts=vm.pageouts,
            swapouts=vm.swapouts,
            swap_used_mb=swap.used_mb,
            thermal=self.read_thermal(),
            free_mb=free_mb,
            uptime_s=self._uptime_s(),
        )


class ScriptedPressureSource:
    """Test double: returns scripted samples in order, then repeats the last one."""

    def __init__(self, samples: Iterable[PressureSample] = ()) -> None:
        self._queue = list(samples)
        self._last = PressureSample()

    def set(self, sample: PressureSample) -> None:
        """Replace what `read` returns from now on (drops anything still queued)."""
        self._queue.clear()
        self._last = sample

    def change(self, **fields: object) -> PressureSample:
        """Derive the next sample from the current one, like a real source moving continuously."""
        self._last = dataclasses.replace(self._last, **fields)  # type: ignore[arg-type]
        return self._last

    def read(self) -> PressureSample:
        if self._queue:
            self._last = self._queue.pop(0)
        return self._last
