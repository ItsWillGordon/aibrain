"""Pure body governor rules.

Everything here is a pure function of a request, a snapshot of the body and the limits; the only
import from the project is core.events. STOP is never refused. Every other request gets a
`Decision` that says why it was allowed or refused, so the command log can record it.

The axis cap is whatever the limits carry (config `body.max_axis`, the link's `policy_cap`); no
lower number is built in. An axis above the cap (or not finite) is REFUSED, never clamped: a unit
slip must not drive. A stop from a high axis takes longer, so a drive above 0.5 is allowed and
flagged `slow_stop_expected`.
"""

from __future__ import annotations

import enum
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

from aibrain.core.events import Origin, may_act, may_command

STALE_TELEMETRY_S = 3.0  # telemetry older than this blocks motion (and stops a running one)
HARD_BURST_S = 3.0  # absolute ceiling for one drive burst (config le 3.0)
AXIS_LIMIT = 1.0  # the wire's own range
SLOW_STOP_ABOVE = 0.5  # a stop from an axis above this takes longer: recorded, never refused
MAX_TURN_DEG = 360.0
AXIS_EPS = 1e-9  # float noise on an axis that equals the cap (0.1 * 3 vs 0.3) is not "over"

# In RUNTIME mode motion is authorised without an arm token only by an allow-listed owner message
# or an engaged, addressed voice session. SYSTEM (console, API, development scripts) needs `armed`
# in every mode; RUNTIME never consults the token, so a console motion in RUNTIME is refused.
RUNTIME_ORIGINS: frozenset[Origin] = frozenset(
    {Origin.MESSAGE_ALLOWLISTED, Origin.OWNER_VERIFIED, Origin.HEARD_ADDRESSED}
)
# The battery-floor reflex ("low battery always docks") is SYSTEM: its dock stays authorised in
# RUNTIME. The port sets `reflex` only for a dock that presents the grant object the reflex
# runner bound to it (port.ReflexGrant, checked by identity). The task id below is only the label
# that dock carries in the command log: passing it as a string authorises nothing.
REFLEX_TASK = "battery_floor"


class CommandKind(enum.Enum):
    DRIVE = "drive"
    TURN = "turn"
    DOCK = "dock"
    UNDOCK = "undock"
    LOOK = "look"
    STOP = "stop"


MOTION_KINDS: frozenset[CommandKind] = frozenset(
    {CommandKind.DRIVE, CommandKind.TURN, CommandKind.DOCK, CommandKind.UNDOCK}
)
REFLEX_KINDS: frozenset[CommandKind] = frozenset({CommandKind.DOCK, CommandKind.DRIVE})


class SessionView(enum.Enum):
    """Mirror of core.state.SessionState (same values; a test pins that)."""

    IDLE_DOCKED = "idle_docked"
    ENGAGED = "engaged"
    DOCKING = "docking"
    HALTED = "halted"


class Mode(enum.Enum):
    """BUILD means development or hardware testing (needs an arm token), RUNTIME means normal."""

    RUNTIME = "runtime"
    BUILD = "build"


class BatteryTier(enum.Enum):
    OK = "ok"  # above warn_pct
    WARN = "warn"  # dock_pct < pct <= warn_pct
    DOCK = "dock"  # hard_pct <= pct <= dock_pct: the reflex docks
    HARD = "hard"  # pct < hard_pct: no motion except dock
    UNKNOWN = "unknown"  # no valid reading


# Reason codes (the no_motion_reasons vocabulary).
INVALID_CONFIG = "invalid_config"
ORIGIN_NOT_ALLOWED = "origin_not_allowed"
BUILD_UNARMED = "build_unarmed"
CONSOLE_UNARMED = "console_unarmed"  # RUNTIME: a SYSTEM (console/dev) motion without `armed`
HALTED = "halted"
QUIET_IDLE_DOCKED = "quiet_idle_docked"
DOCKING_IN_PROGRESS = "docking_in_progress"
LINK_DOWN = "link_down"
TELEMETRY_STALE = "telemetry_stale"
NO_LEASE = "no_lease"
PREEMPTED = "preempted"
VETO_PREFIX = "veto:"
BATTERY_HARD = "battery_hard"
BATTERY_UNKNOWN = "battery_unknown"
DOCKED_CHARGING = "docked_charging"
ALREADY_DOCKED = "already_docked"
UNCALIBRATED = "uncalibrated"
NOT_FINITE = "not_finite"
AXIS_OVER_CAP = "axis_over_cap"
BAD_DURATION = "bad_duration"
BURST_TOO_LONG = "burst_too_long"
BAD_DEGREES = "bad_degrees"
TURN_TOO_LARGE = "turn_too_large"
STOP_ALWAYS_ALLOWED = "stop_always_allowed"
OK = "ok"

# Notes on an allowed decision (never a refusal).
NOTE_SLOW_STOP = "slow_stop_expected"
NOTE_BATTERY_WARN = "battery_warn"
NOTE_BATTERY_DOCK_DUE = "battery_dock_due"


def _is_num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def effective_axis_cap(max_axis: float, policy_cap: float | None = None) -> float:
    """The cap the governor enforces: config `max_axis`, and the bridge's `policy_cap` when it
    is known. The lower of the two READ values; nothing is hard-coded below them.

    ValueError for a value that is not finite or not in (0, 1]."""
    caps = [max_axis] if policy_cap is None else [max_axis, policy_cap]
    for c in caps:
        if not _is_num(c) or not 0.0 < c <= AXIS_LIMIT:
            raise ValueError("an axis cap must be finite and in (0, 1]")
    return float(min(caps))


@dataclass(frozen=True)
class Limits:
    """Numbers the rules need, read from config (and INFO) by the caller."""

    axis_cap: float
    max_burst_s: float
    warn_pct: float
    dock_pct: float
    hard_pct: float
    stale_telemetry_s: float = STALE_TELEMETRY_S
    max_turn_deg: float = MAX_TURN_DEG

    def __post_init__(self) -> None:
        if not _is_num(self.axis_cap) or not 0.0 < self.axis_cap <= AXIS_LIMIT:
            raise ValueError("axis_cap must be finite and in (0, 1]")
        if not _is_num(self.max_burst_s) or not 0.0 < self.max_burst_s <= HARD_BURST_S:
            raise ValueError(f"max_burst_s must be in (0, {HARD_BURST_S}]")
        if not all(_is_num(p) for p in (self.warn_pct, self.dock_pct, self.hard_pct)):
            raise ValueError("battery thresholds must be finite")
        if not 100.0 >= self.warn_pct > self.dock_pct > self.hard_pct >= 0.0:
            raise ValueError("battery thresholds need warn_pct > dock_pct > hard_pct")
        if not _is_num(self.stale_telemetry_s) or self.stale_telemetry_s <= 0.0:
            raise ValueError("stale_telemetry_s must be positive and finite")
        if not _is_num(self.max_turn_deg) or self.max_turn_deg <= 0.0:
            raise ValueError("max_turn_deg must be positive and finite")


@dataclass(frozen=True)
class BodyView:
    """What the body looks like right now. Built by the port from the bridge client's state."""

    halted: bool
    session: SessionView
    mode: Mode
    armed: bool
    config_valid: bool
    link_up: bool
    telemetry_age_s: float | None  # None: no telemetry yet
    lease_held: bool
    preempted: bool
    calibrated: bool
    battery_pct: float | None
    charging: bool | None
    docked: bool | None
    vetoes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MotionRequest:
    kind: CommandKind
    origin: Origin
    ly: float = 0.0
    rx: float = 0.0
    duration_s: float = 0.0
    degrees: float = 0.0
    reflex: bool = False  # the battery-floor reflex (set by the port for its bound grant only)


def runtime_authorised(req: MotionRequest) -> bool:
    """May this request move in RUNTIME without `armed`? See RUNTIME_ORIGINS and `reflex`.

    A SYSTEM request that is not the reflex (an automatic return to the dock, say) is not
    authorised here, so in RUNTIME it is refused as CONSOLE_UNARMED. It fails safe."""
    if req.origin in RUNTIME_ORIGINS:
        return True
    return req.reflex and req.origin is Origin.SYSTEM and req.kind in REFLEX_KINDS


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str  # OK, STOP_ALWAYS_ALLOWED, or the first refusing reason
    reasons: tuple[str, ...]  # every refusing reason (empty when allowed)
    kind: CommandKind
    ly: float  # the values to send (as asked, within the cap); 0.0 when refused
    rx: float
    duration_s: float
    degrees: float
    notes: tuple[str, ...]


def battery_tier(pct: float | None, limits: Limits) -> BatteryTier:
    """Boundaries: warn at pct <= warn_pct, dock at pct <= dock_pct, hard BELOW hard_pct."""
    if pct is None or not _is_num(pct) or not 0.0 <= pct <= 100.0:
        return BatteryTier.UNKNOWN
    if pct < limits.hard_pct:
        return BatteryTier.HARD
    if pct <= limits.dock_pct:
        return BatteryTier.DOCK
    if pct <= limits.warn_pct:
        return BatteryTier.WARN
    return BatteryTier.OK


def _session_reasons(view: BodyView, kind: CommandKind) -> list[str]:
    """One branch per session state; the match is exhaustive over SessionView."""
    s = view.session
    if s is SessionView.HALTED:
        return [HALTED]
    if s is SessionView.IDLE_DOCKED:
        if kind is CommandKind.DOCK:
            # knocked or carried off the dock: low battery always docks; on the dock it is a no-op
            return []
        return [QUIET_IDLE_DOCKED]
    if s is SessionView.DOCKING:
        # the robot runs its own dock routine: nothing may drive over it (STOP and dock pass)
        busy = kind in (CommandKind.DRIVE, CommandKind.TURN, CommandKind.UNDOCK)
        return [DOCKING_IN_PROGRESS] if busy else []
    if s is SessionView.ENGAGED:
        return []
    raise AssertionError(f"unhandled session state {s!r}")  # pragma: no cover


def state_reasons(view: BodyView, limits: Limits, kind: CommandKind) -> tuple[str, ...]:
    """Refusals that depend on the body only (not on the request's numbers or origin).

    For LOOK only the link matters (it moves nothing); STOP has none."""
    if kind is CommandKind.STOP:
        return ()
    out: list[str] = []
    if not view.link_up:
        out.append(LINK_DOWN)
    if kind is CommandKind.LOOK:
        return tuple(out)
    if not view.config_valid:
        out.append(INVALID_CONFIG)
    if view.mode is Mode.BUILD and not view.armed:
        out.append(BUILD_UNARMED)
    if view.halted:
        out.append(HALTED)
    for r in _session_reasons(view, kind):
        if r not in out:
            out.append(r)
    age = view.telemetry_age_s
    if age is None or not _is_num(age) or age < 0.0 or age > limits.stale_telemetry_s:
        out.append(TELEMETRY_STALE)
    if not view.lease_held:
        out.append(NO_LEASE)
    if view.preempted:
        out.append(PREEMPTED)
    out.extend(VETO_PREFIX + name for name in view.vetoes)
    tier = battery_tier(view.battery_pct, limits)
    if tier is BatteryTier.HARD and kind is not CommandKind.DOCK:
        out.append(BATTERY_HARD)
    elif tier is BatteryTier.UNKNOWN and kind is not CommandKind.DOCK:
        out.append(BATTERY_UNKNOWN)
    on_dock = view.charging is True or view.docked is True
    if on_dock and kind in (CommandKind.DRIVE, CommandKind.TURN):
        out.append(DOCKED_CHARGING)  # drive veto; UNDOCK is the way off the dock
    if on_dock and kind is CommandKind.DOCK:
        out.append(ALREADY_DOCKED)
    if kind is CommandKind.TURN and not view.calibrated:
        out.append(UNCALIBRATED)
    return tuple(out)


def _refuse(req: MotionRequest, reasons: tuple[str, ...]) -> Decision:
    return Decision(
        allowed=False,
        reason=reasons[0],
        reasons=reasons,
        kind=req.kind,
        ly=0.0,
        rx=0.0,
        duration_s=0.0,
        degrees=0.0,
        notes=(),
    )


def decide(req: MotionRequest, view: BodyView, limits: Limits) -> Decision:
    """The governor decision for one request. STOP is always allowed."""
    if req.kind is CommandKind.STOP:
        return Decision(
            allowed=True,
            reason=STOP_ALWAYS_ALLOWED,
            reasons=(),
            kind=req.kind,
            ly=0.0,
            rx=0.0,
            duration_s=0.0,
            degrees=0.0,
            notes=(),
        )
    reasons = list(state_reasons(view, limits, req.kind))
    if not may_act(req.origin):
        reasons.insert(0, ORIGIN_NOT_ALLOWED)
    elif (
        req.kind in MOTION_KINDS
        and view.mode is Mode.RUNTIME
        and not view.armed
        and not runtime_authorised(req)
    ):
        reasons.insert(0, CONSOLE_UNARMED)  # BUILD has BUILD_UNARMED from state_reasons
    ly = rx = dur = deg = 0.0
    if req.kind is CommandKind.DRIVE:
        cap = limits.axis_cap
        if not (_is_num(req.ly) and _is_num(req.rx)):
            reasons.append(AXIS_OVER_CAP)  # a value that is not a number is over any cap
            reasons.append(NOT_FINITE)
        elif abs(req.ly) > cap + AXIS_EPS or abs(req.rx) > cap + AXIS_EPS:
            reasons.append(AXIS_OVER_CAP)  # refused, never clamped (a unit slip must not drive)
        else:
            ly, rx = float(req.ly), float(req.rx)
        if not _is_num(req.duration_s):
            reasons.append(NOT_FINITE)
        else:
            if req.duration_s <= 0.0:
                reasons.append(BAD_DURATION)
            elif req.duration_s > limits.max_burst_s:
                reasons.append(BURST_TOO_LONG)
            dur = float(req.duration_s)
    elif req.kind is CommandKind.TURN:
        if not _is_num(req.degrees):
            reasons.append(NOT_FINITE)
        elif req.degrees == 0.0:
            reasons.append(BAD_DEGREES)
        elif abs(req.degrees) > limits.max_turn_deg:
            reasons.append(TURN_TOO_LARGE)
        else:
            deg = float(req.degrees)
    if reasons:
        return _refuse(req, tuple(reasons))
    notes: list[str] = []
    if req.kind is CommandKind.DRIVE and max(abs(ly), abs(rx)) > SLOW_STOP_ABOVE:
        notes.append(NOTE_SLOW_STOP)
    if req.kind in MOTION_KINDS:
        tier = battery_tier(view.battery_pct, limits)
        if tier is BatteryTier.WARN:
            notes.append(NOTE_BATTERY_WARN)
        elif tier is BatteryTier.DOCK:
            notes.append(NOTE_BATTERY_DOCK_DUE)
    return Decision(
        allowed=True,
        reason=OK,
        reasons=(),
        kind=req.kind,
        ly=ly,
        rx=rx,
        duration_s=dur,
        degrees=deg,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class LatchView:
    """One consistent read of the latch: who tripped it last, why, the trip
    number and when. `seq` counts every trip since start (a re-trip while halted counts too) and
    is never reset, so a later trip by anyone is always visible as a higher number."""

    halted: bool
    reason: str  # the latest trip's id ("boot" at start, "" once cleared)
    origin: Origin | None  # the latest trip's origin; None at boot and once cleared
    seq: int  # trips since start; 0 = only the boot latch
    tripped_ns: int | None  # monotonic ns of the latest trip; None at boot, unknown or cleared


class HaltLatch:
    """The `halted` latch: set by any STOP from any origin; cleared only by an owner-tier origin
    (an allow-listed ResumeRequested) or by the owner's console resume. Starts set (boot).
    Each trip also records its reason, origin, a trip number and the time (`now_ns`, optional):
    bookkeeping only, the halted flag is set first and nothing recorded can keep it from being
    set or change who may clear it."""

    def __init__(self, halted: bool = True, *, now_ns: Callable[[], int] | None = None) -> None:
        self._lock = threading.Lock()
        self._halted = halted
        self._reason = "boot" if halted else ""
        self._origin: Origin | None = None
        self._seq = 0
        self._tripped_ns: int | None = None
        self._now_ns = now_ns

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def reason(self) -> str:
        return self._reason

    def trip(self, reason: str, origin: Origin | None = None) -> None:
        """Set the latch. Callable from any thread; never refused, never raises."""
        with self._lock:
            self._halted = True  # first: the bookkeeping below can never keep this from being set
            self._reason = reason
            self._origin = origin if isinstance(origin, Origin) else None
            self._seq += 1
            self._tripped_ns = self._stamp()

    def _stamp(self) -> int | None:
        if self._now_ns is None:
            return None
        try:
            return int(self._now_ns())
        except Exception:
            return None

    def snapshot(self) -> LatchView:
        """Every field from one moment (taken under the lock)."""
        with self._lock:
            return LatchView(
                halted=self._halted,
                reason=self._reason,
                origin=self._origin,
                seq=self._seq,
                tripped_ns=self._tripped_ns,
            )

    def clear(self, origin: Origin, *, console: bool = False) -> bool:
        """True when cleared. Only OWNER_VERIFIED or MESSAGE_ALLOWLISTED, or SYSTEM through the
        owner's console, may clear; any other origin leaves the latch set. `seq` is kept."""
        allowed = may_command(origin) or (console and origin is Origin.SYSTEM)
        if not allowed:
            return False
        with self._lock:
            self._halted = False
            self._reason = ""
            self._origin = None
            self._tripped_ns = None
        return True
