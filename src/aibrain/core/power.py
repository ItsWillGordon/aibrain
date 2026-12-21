"""Mac power state for the core governor.

Read-only: parses `pmset -g batt` and `pmset -g assertions` output (no setting is ever changed
here), tracks how long the Mac has been on battery (> 10 min behaves as governor level L2 and
earns exactly one notice per battery episode) and checks that the keep-awake assertion held by
dev.aibrain.awake exists.
"""

from __future__ import annotations

import dataclasses
import re

from aibrain.core.clock import Clock
from aibrain.core.pressure import ParseError, Runner, run_command

BATT_ARGV = ("/usr/bin/pmset", "-g", "batt")
ASSERTIONS_ARGV = ("/usr/bin/pmset", "-g", "assertions")
SLEEP_ASSERTION = "PreventUserIdleSystemSleep"
CAFFEINATE_PROCESS = "caffeinate"
LEAN_AFTER_S = 600.0  # Mac on battery for longer than this behaves as L2

_NS = 1_000_000_000
_SOURCE_RE = re.compile(r"Now drawing from\s+'([^']+)'", re.IGNORECASE)
_BATT_RE = re.compile(r"(\d{1,3})%\s*;\s*([^;\n]+?)\s*(?:;|$)", re.MULTILINE)
_SYSTEM_WIDE_RE = re.compile(rf"^\s*{SLEEP_ASSERTION}\s+(\d+)\s*$", re.MULTILINE)
_PROCESS_RE = re.compile(
    rf"pid\s+(\d+)\(([^)]*)\):\s*\[[^\]]*\]\s+[\d:]+\s+{SLEEP_ASSERTION}\s+named:\s*\"([^\"]*)\""
)


@dataclasses.dataclass(frozen=True)
class PowerState:
    on_battery: bool
    battery_pct: int | None  # None when the machine has no internal battery
    charge_state: str  # "charged", "charging", "discharging", "" when there is no battery


@dataclasses.dataclass(frozen=True)
class SleepAssertion:
    pid: int
    process: str
    name: str


@dataclasses.dataclass(frozen=True)
class AssertionStatus:
    system_wide_count: int
    holders: tuple[SleepAssertion, ...]


def parse_pmset_batt(text: str) -> PowerState:
    """Parse `pmset -g batt`. The first line names the source: 'AC Power' or 'Battery Power'."""
    src = _SOURCE_RE.search(text)
    if src is None:
        raise ParseError("pmset batt: no 'Now drawing from' line")
    batt = _BATT_RE.search(text)
    pct = int(batt.group(1)) if batt else None
    if pct is not None and not 0 <= pct <= 100:
        raise ParseError(f"pmset batt: percentage out of range: {pct}")
    return PowerState(
        on_battery="battery" in src.group(1).lower(),
        battery_pct=pct,
        charge_state=batt.group(2).strip().lower() if batt else "",
    )


def parse_assertions(text: str) -> AssertionStatus:
    """Parse `pmset -g assertions` for the idle-sleep prevention assertion."""
    if "Assertion status system-wide" not in text:
        raise ParseError("pmset assertions: unrecognised output")
    wide = _SYSTEM_WIDE_RE.search(text)
    holders = tuple(
        SleepAssertion(pid=int(pid), process=proc, name=name)
        for pid, proc, name in _PROCESS_RE.findall(text)
    )
    return AssertionStatus(system_wide_count=int(wide.group(1)) if wide else 0, holders=holders)


def caffeinate_assertion_present(
    status: AssertionStatus, process: str = CAFFEINATE_PROCESS
) -> bool:
    """True when `process` holds a PreventUserIdleSystemSleep assertion."""
    return any(h.process == process for h in status.holders)


class PowerMonitor:
    """Tracks battery duration on the injected clock; one notice per battery episode."""

    def __init__(self, clock: Clock, lean_after_s: float = LEAN_AFTER_S) -> None:
        self._clock = clock
        self._lean_after_s = lean_after_s
        self._since_ns: int | None = None
        self._notified = False

    def update(self, state: PowerState) -> None:
        if not state.on_battery:
            self._since_ns = None
            self._notified = False
        elif self._since_ns is None:
            self._since_ns = self._clock.monotonic_ns()

    @property
    def on_battery_s(self) -> float:
        """Seconds on battery so far; 0.0 on AC. This feeds PressureSample.on_battery_s."""
        if self._since_ns is None:
            return 0.0
        return (self._clock.monotonic_ns() - self._since_ns) / _NS

    @property
    def lean(self) -> bool:
        """On battery longer than the limit: behave as L2."""
        return self.on_battery_s > self._lean_after_s

    def take_notice(self) -> bool:
        """True exactly once per battery episode, the first time `lean` holds."""
        if self.lean and not self._notified:
            self._notified = True
            return True
        return False


class SystemPowerReader:
    """Runs the read-only pmset queries and parses them."""

    def __init__(self, runner: Runner = run_command) -> None:
        self._run = runner

    def read_state(self) -> PowerState:
        return parse_pmset_batt(self._run(BATT_ARGV))

    def read_assertions(self) -> AssertionStatus:
        return parse_assertions(self._run(ASSERTIONS_ARGV))

    def caffeinate_ok(self) -> bool:
        return caffeinate_assertion_present(self.read_assertions())
