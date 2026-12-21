"""SimLink: an in-process stand-in for the robot link, for this repo's tests and demo.

Written for this repo's tests and demo; the robot link is private and not part of this repo. It fits
`aibrain.body.port.BridgeLike`, so the real `BridgeBodyPort` runs over it unchanged, and it models
the three things the brain relies on from the link:

* DRIVE is a setpoint with a time to live. `drive()` refreshes it at `hz` until it is cancelled;
  each setpoint is valid for `ttl_ms`. When refreshes stop (the caller stalled, or the link went
  down) the deadman zeroes the motors once the last setpoint has expired. Nothing has to arrive
  for that to happen: it is judged against the clock whenever the motors are read.
* STOP zeroes the motors at once, from the loop (`stop()`) or from another thread
  (`SimStopClient`, the shape `EmergencyStop` wants). A drive that is still in flight when a
  STOP lands writes nothing more.
* Battery, dock state, lease and link state are plain attributes a test can set.

It does not model video, audio, or the link's own STOP latch. Every change of
the motors is recorded in `writes`, which is what the tests assert on. Time comes from the
injected Clock, so with a ManualClock nothing here depends on real time.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Any

from aibrain.body.link_api import BridgeError, ClientState
from aibrain.core.clock import Clock

_NS = 1_000_000_000
_MS = 1_000_000

SETPOINT = "setpoint"  # a DRIVE frame set the motors
DRIVE_END = "drive_end"  # the drive call ended and zeroed them itself
STOP = "stop"  # a STOP zeroed them
DEADMAN = "deadman"  # the last setpoint expired with no refresh

DOCKED = 1  # dock_state()["state"] values, as the port reads them
UNDOCKED = 2


@dataclass(frozen=True)
class MotorWrite:
    """One change of the motors: when, the two axes and what caused it."""

    t_ns: int
    ly: float
    rx: float
    cause: str

    @property
    def moving(self) -> bool:
        return self.ly != 0.0 or self.rx != 0.0


class SimLink:
    """See the module docstring. Starts connected, undocked, lease held, battery 80 %."""

    def __init__(
        self,
        clock: Clock,
        *,
        battery_pct: float = 80.0,
        docked: bool = False,
        dock_after_s: float = 3.0,
    ) -> None:
        if dock_after_s < 0.0:
            raise ValueError("dock_after_s must not be negative")
        self._clock = clock
        self._lock = threading.Lock()
        self.link_up = True
        self.lease_held = True
        self.battery_pct = battery_pct
        self.docked = docked
        self.dock_after_s = dock_after_s
        self.stall_refresh = False  # fault: a running drive stops refreshing its setpoint
        self.writes: list[MotorWrite] = []
        self.stops = 0
        self.docks = 0
        self._ly = 0.0
        self._rx = 0.0
        self._expires_ns: int | None = None
        self._dock_due_ns: int | None = None
        self._driving = False
        self._stop_seq = 0

    # ---- BridgeLike ----------

    @property
    def state(self) -> ClientState:
        return ClientState.CONNECTED if self.link_up else ClientState.LOST

    @property
    def lease_id(self) -> int | None:
        return 1 if self.lease_held and self.link_up else None

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        """Hold the setpoint (ly, rx), refreshed at `hz`, until cancelled. Ends with a zero write
        of its own, as the real client's drive does."""
        if ttl_ms <= 0 or hz <= 0.0:
            raise ValueError("ttl_ms and hz must be positive")
        if not self.link_up:
            raise BridgeError("link down")
        if self.lease_id is None:
            raise BridgeError("no_lease", reason="no_lease")
        if self._driving:
            raise BridgeError("drive already running", reason="drive_busy")
        self._driving = True
        seq = self._stop_seq
        try:
            while True:
                if not self.link_up:
                    # the link dropped under a running drive: the caller must learn of it (the
                    # deadman, not this call, is what zeroes the motors)
                    raise BridgeError("link lost during drive")
                if not self.stall_refresh and seq == self._stop_seq:
                    self._set(float(ly), float(rx), ttl_ms)
                await self._clock.sleep(1.0 / hz)
        finally:
            self._driving = False
            if self.link_up and not self.stall_refresh and seq == self._stop_seq:
                self._zero(DRIVE_END)

    async def stop(self) -> bool:
        """STOP from the loop. True when the link took it."""
        await asyncio.sleep(0)
        return self.stop_now()

    async def dock(self) -> dict[str, Any]:
        """Start the robot's own dock routine: acknowledged at once, docked `dock_after_s` later."""
        if not self.link_up:
            raise BridgeError("link down")
        self.docks += 1
        with self._lock:
            self._dock_due_ns = self._clock.monotonic_ns() + round(self.dock_after_s * _NS)
        return {"kind": "ACK"}

    def battery(self) -> dict[str, Any] | None:
        self._settle()
        return {"percent": self.battery_pct, "charging": 1 if self.docked else 0}

    def dock_state(self) -> dict[str, Any]:
        self._settle()
        routine = "docking" if self._dock_due_ns is not None else None
        return {"state": DOCKED if self.docked else UNDOCKED, "routine": routine}

    # ---- the stop-only line and the robot's side ----------

    def stop_now(self) -> bool:
        """STOP, callable from any thread. Zeroes the motors and cancels a dock in progress."""
        with self._lock:
            self.stops += 1
            self._stop_seq += 1
            if not self.link_up:
                return False
            self._dock_due_ns = None
        self._zero(STOP)
        return True

    @property
    def motors(self) -> tuple[float, float]:
        """The axes the robot is being driven with right now (after the deadman had its say)."""
        self._settle()
        return self._ly, self._rx

    @property
    def moving(self) -> bool:
        return self.motors != (0.0, 0.0)

    def moving_writes(self) -> list[MotorWrite]:
        """The writes that set a non-zero axis: empty means the robot was never told to move."""
        self._settle()
        return [w for w in self.writes if w.moving]

    def pick_up_off_dock(self) -> None:
        """The robot is taken off its dock (or drove off it): no longer docked or charging."""
        self.docked = False

    # ---- internals ----------

    def _set(self, ly: float, rx: float, ttl_ms: int) -> None:
        with self._lock:
            now = self._clock.monotonic_ns()
            self._expire_locked(now)
            if (ly, rx) != (self._ly, self._rx):
                self.writes.append(MotorWrite(now, ly, rx, SETPOINT))
            self._ly, self._rx = ly, rx
            self._expires_ns = now + ttl_ms * _MS
            if ly != 0.0 or rx != 0.0:
                self.docked = False  # it drove off the dock

    def _zero(self, cause: str) -> None:
        with self._lock:
            now = self._clock.monotonic_ns()
            self._expire_locked(now)
            if (self._ly, self._rx) != (0.0, 0.0):
                self.writes.append(MotorWrite(now, 0.0, 0.0, cause))
            self._ly = self._rx = 0.0
            self._expires_ns = None

    def _settle(self) -> None:
        """Apply what time alone does: the deadman, and the dock routine reaching the dock."""
        with self._lock:
            now = self._clock.monotonic_ns()
            self._expire_locked(now)
            if self._dock_due_ns is not None and now >= self._dock_due_ns:
                self._dock_due_ns = None
                self.docked = True

    def _expire_locked(self, now: int) -> None:
        exp = self._expires_ns
        if exp is not None and now > exp and (self._ly, self._rx) != (0.0, 0.0):
            self.writes.append(MotorWrite(exp, 0.0, 0.0, DEADMAN))
            self._ly = self._rx = 0.0
            self._expires_ns = None


class SimStopClient:
    """The stop-only connection `EmergencyStop` holds: a blocking `stop()` for its own thread."""

    def __init__(self, link: SimLink) -> None:
        self._link = link

    def stop(self, timeout: float = 0.02) -> bool:
        del timeout  # the simulated link answers at once
        return self._link.stop_now()
