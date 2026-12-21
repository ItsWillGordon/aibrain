"""BodyPort: the one door to the robot's motion.

Every drive, turn, dock, undock and look request passes the pure governor rules first
(`governor_rules.decide`); STOP never does. The only implementation here is bridge-backed
(`BridgeBodyPort` over anything that fits `BridgeLike`). Only DRIVE setpoints exist: no distance
or timed-move message is referenced anywhere.

Named vetoes are callables the port polls; any active veto, and any veto that raises, blocks
motion and none can block STOP. Origin vetoes see the request's origin and motion channel
(`motion_channel`, a ContextVar): one that is on (or raises) refuses that motion, and stops a
running motion of that (origin, channel) within ORIGIN_VETO_POLL_S plus the stop itself. Request
vetoes see the whole request. All three kinds share one name space.
Every command and decision is written to the CommandLog first; a motion that cannot be logged
is refused. One motion of any kind (drive burst, turn, dock, undock) runs at a time, and STOP ends
whatever runs: it is sent first, before any bookkeeping, and cancels the running skill.

The drive gate (`DriveGate`) is the hook for a motion guard supplied by another module. The guard
itself is not part of this repo; the hook and its fail-closed behaviour are.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import math
import re
from collections.abc import Awaitable, Callable, Generator
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

from aibrain.body import governor_rules as gr
from aibrain.body.command_log import (
    PHASE_DECISION,
    PHASE_END,
    PHASE_START,
    PHASE_STOP,
    CommandLog,
    clean_id,
)
from aibrain.body.link_api import BridgeError, ClientState
from aibrain.core.bus import spawn
from aibrain.core.clock import Clock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

BURST_ACTIVE = "burst_active"
COMMAND_LOG_UNWRITABLE = "command_log_unwritable"
SKILL_UNAVAILABLE = "skill_unavailable"
EXPRESS_UNAVAILABLE = "express_unavailable"
BRIDGE_ERROR = "bridge_error"
STOPPED = "stopped"
STOP_LATCHED = "stop_latched"  # the bridge's refusal while its own STOP latch is set
OWN_STOP_WAIT_S = 0.5  # how long a dock waits for its own drive end's stop confirmation
NOT_IN_SKILL = "not_in_skill"
INVALID_CHUNK = "invalid_chunk"
TURN_CHUNK_DEG = 30.0  # a turn runs in chunks of at most this many degrees, one burst each
ORIGIN_VETO_POLL_S = 0.25  # a running motion re-checks the origin vetoes this often
ORIGIN_WATCH_UNAVAILABLE = "origin_watch_unavailable"

_VETO_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_NS = 1_000_000_000
# The docked reading an undock's come-out exemption may rest on is recent only when a fresh
# BATTERY reading says charging, an INFO said docked, or the arrival was seen this long ago
DOCK_READING_FRESH_S = 15.0
# At an undock's start with no recent docked reading, one fresh INFO read (client.status) is
# waited for at most this long; a docked state there counts as recent
DOCK_INFO_READ_S = 1.0
# The stop generation of the skill running in this task. It is set before the task is created, so
# the task and everything it awaits inherit it; None outside a skill.
_SKILL_GEN: contextvars.ContextVar[int | None] = contextvars.ContextVar("skill_gen", default=None)
# The channel a motion request comes from ("voice", "console", "message"); None when unset. Set
# with `motion_channel`, so the awaits and the tasks created inside the block inherit it.
_MOTION_CHANNEL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "motion_channel", default=None
)


# Voice turns cannot cause motion in this version. This is the one switch. It is OFF and there is
# deliberately no setting to enable it: no config key, CLI or env var reads or sets it, and no
# other module mentions it (a test pins that). The gate is on PROVENANCE (the `voice_turn` marker
# below), never on the origin or on the motion_channel tag: a motion request made in a voice turn,
# whatever its origin or tier (OWNER_VERIFIED included), is refused. STOP is never gated (it does
# not pass `_gate`). Known limit: the marker is a ContextVar, so the gate holds only where the
# context is carried (see below).
VOICE_MOTION_ENABLED: bool = False
VOICE_MOTION_CHANNEL = "voice"
VOICE_MOTION_OFF = "voice_motion_off"
# True inside a voice turn. Like motion_channel it is a ContextVar: copied into asyncio tasks
# (create_task, TaskGroup, to_thread) but NOT into a raw thread or run_in_executor. A request
# that hops through one of those inside a voice turn loses the marker and is NOT caught by this
# gate (the origin, latch and cap rules still apply to it). No module in this repo makes such a
# hop on a motion path; tests pin both the limit and that.
_VOICE_TURN: contextvars.ContextVar[bool] = contextvars.ContextVar("voice_turn", default=False)


@contextlib.contextmanager
def voice_turn() -> Generator[None]:
    """Mark everything done inside the block (and in tasks created there) as a voice turn's."""
    token = _VOICE_TURN.set(True)
    try:
        yield
    finally:
        _VOICE_TURN.reset(token)


def in_voice_turn() -> bool:
    return _VOICE_TURN.get() is not False


@contextlib.contextmanager
def motion_channel(name: str) -> Generator[None]:
    """Tag every motion request made inside the block (and in tasks created there) with `name`."""
    if not _VETO_NAME.match(name):
        raise ValueError("motion channel must be lower_snake, at most 32 characters")
    token = _MOTION_CHANNEL.set(name)
    try:
        yield
    finally:
        _MOTION_CHANNEL.reset(token)


def current_motion_channel() -> str | None:
    return _MOTION_CHANNEL.get()


def voice_motion_blocked() -> bool:
    """True when the motion request being made is a voice turn's and the switch is off."""
    return in_voice_turn() and VOICE_MOTION_ENABLED is not True


class ReflexGrant:
    """The capability the battery-floor reflex presents with its dock. It carries nothing; the
    port compares it by identity with the one grant bound to it at wiring (`bind_reflex_grant`),
    so no string or value a caller can type stands in for it. It guards against a request path
    reusing the reflex's task id. It is not a defence against code that already holds the port
    object and runs before the reflex runner is wired: that code could bind a grant of its own."""

    __slots__ = ()


class _MotionStopped(Exception):
    """The running skill was cancelled (by STOP)."""


class BodyRefused(Exception):
    """A request the governor (or a missing skill) refused; `reason` is the first refusal code."""

    def __init__(self, reason: str, decision: gr.Decision | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.decision = decision


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    decision: gr.Decision | None
    reason: str = ""
    error: str = ""


@dataclass(frozen=True)
class BurstResult(ActionResult):
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class Snapshot:
    jpeg: bytes
    ts_ns: int


@dataclass(frozen=True)
class BodyState:
    battery_pct: float | None
    charging: bool | None
    docked: bool | None
    link_up: bool
    lease_held: bool
    halted: bool
    session: str
    telemetry_age_s: float | None
    no_motion_reasons: tuple[str, ...]
    vetoes: tuple[str, ...]
    latch: gr.LatchView | None = None  # who tripped the latch last, why, seq, when


def latch_api(view: gr.LatchView | None, halted: bool, now_ns: int) -> dict[str, Any]:
    """The api_state `latch` object: {halted, reason, origin, seq, age_ms}. Ids and enum
    values only: `reason` is a clean id, `origin` an Origin value; both None when not halted.
    No view (a port without one): `halted` alone, the rest None."""
    if view is None:
        return {"halted": bool(halted), "reason": None, "origin": None, "seq": None, "age_ms": None}
    on = view.halted
    age: int | None = None
    if on and view.tripped_ns is not None:
        age = max(0, (now_ns - view.tripped_ns) // 1_000_000)
    return {
        "halted": on,
        "reason": (clean_id(view.reason) or None) if on else None,
        "origin": view.origin.value if on and view.origin is not None else None,
        "seq": view.seq,
        "age_ms": age,
    }


class BodyPort(Protocol):
    """What the rest of the core may ask of the robot."""

    async def drive(
        self, ly: float, rx: float, duration_s: float, *, origin: Origin, task_id: str
    ) -> BurstResult: ...

    async def stop(self, reason: str, *, origin: Origin = Origin.SYSTEM) -> bool: ...

    async def dock(
        self, *, origin: Origin, task_id: str, grant: ReflexGrant | None = None
    ) -> ActionResult: ...

    async def undock(self, *, origin: Origin, task_id: str) -> ActionResult: ...

    async def look(self, *, origin: Origin, task_id: str) -> Snapshot: ...

    async def turn_toward(
        self, degrees: float, *, origin: Origin, task_id: str
    ) -> ActionResult: ...

    async def express(self, name: str) -> ActionResult: ...

    def state(self) -> BodyState: ...


class BridgeLike(Protocol):
    """The part of the robot-link client the port uses (the simulated link fits as well)."""

    @property
    def state(self) -> ClientState: ...

    @property
    def lease_id(self) -> int | None: ...

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None: ...

    async def stop(self) -> bool: ...

    async def dock(self) -> dict[str, Any]: ...

    def battery(self) -> dict[str, Any] | None: ...

    def dock_state(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class BodySkills:
    """Skills are injected (the calibrated turn and undock are not in this repo). A missing skill
    refuses its command."""

    turn: Callable[[float], Awaitable[None]] | None = None
    undock: Callable[[], Awaitable[None]] | None = None
    look: Callable[[], Awaitable[Snapshot]] | None = None
    # upper bound of a turn's motion seconds from the skill's own plan; None, an
    # error or a non-finite/negative answer falls back to one max burst per TURN_CHUNK_DEG
    turn_seconds: Callable[[float], float] | None = None
    # the whole undock plan's motion seconds (bursts, gaps, the undocked-reading wait); None, an
    # error or a non-finite/non-positive answer falls back to one max burst
    undock_seconds: Callable[[], float] | None = None
    # (pulses, degrees per pulse) the turn skill really turns for a
    # request (whole calibrated pulses); None, an error or a bad answer books an unknown angle
    turn_plan: Callable[[float], tuple[int, float] | None] | None = None


Veto = Callable[[], bool]
# (origin, channel) -> True to refuse (and stop) motion of that origin from that channel
OriginVeto = Callable[[Origin, str | None], bool]
# the request itself -> True to refuse it (a motion guard's request-aware veto)
RequestVeto = Callable[[gr.MotionRequest], bool]
GUARD_ARC = "guard_arc_unjudged"  # a drive turning while it translates: the guard has no arc model
GUARD_CLAMPED = "guard_clamped"  # an ok drive the guard's verdict made slower or shorter


@dataclass(frozen=True)
class GateStep:
    """A drive gate's answer for one translating step. `allowed` False: refused (the
    request goes to the governor unchanged and the gate's request veto refuses it there). True:
    send `ly`, `rx`, `duration_s` (never faster, farther or longer than asked; `clamped` when
    the verdict cut it). `token` is the gate's own bookkeeping, handed back to `sent`."""

    allowed: bool
    ly: float = 0.0
    rx: float = 0.0
    duration_s: float = 0.0
    reason: str = ""
    clamped: bool = False
    token: Any = None


class DriveGate(Protocol):
    """A motion guard, supplied by another module, for every motion that reaches the port.
    `judge` before every translating drive frame and undock chunk, `sent` after it (`ran` False:
    nothing was commanded); `pivot` before and `pivoted` after every pivot (a TURN, or rx-only
    drive frames). STOP and zero frames never reach it. None of these may raise into motion.
    `begin_undock(docked, arrival)` / `end_undock()` bracket an undock (docked: a recent docked
    reading at its start; arrival: which dock arrival that is), and only that undock's forward
    chunks are judged with `undock=True`: the come-out may be exempt from one of the guard's
    rules when it starts docked, once per dock arrival."""

    @property
    def veto_name(self) -> str: ...

    def request_active(self, req: gr.MotionRequest) -> bool: ...

    async def judge(
        self,
        ly: float,
        rx: float,
        duration_s: float,
        *,
        origin: Origin,
        task_id: str,
        undock: bool = False,
    ) -> GateStep: ...

    def sent(self, step: GateStep, *, ran: bool) -> None: ...

    async def pivot(self, *, origin: Origin, task_id: str) -> None: ...

    def pivoted(self, degrees: float | None) -> None: ...

    def pivoted_pulses(self, pulses: int, per_pulse_deg: float) -> None: ...

    def begin_undock(self, docked: bool, arrival: int | None = None) -> None: ...

    def end_undock(self) -> None: ...


def _zero_frame(ly: Any, rx: Any) -> bool:
    """A zero DRIVE frame (both axes exactly 0): never judged by the drive gate."""
    try:
        return bool(ly == 0.0 and rx == 0.0)
    except Exception:
        return False


def _pivot_frame(ly: Any, rx: Any) -> bool:
    """rx only (a pivot by drive frames): booked by the drive gate, never refused by it."""
    try:
        return bool(ly == 0.0 and rx != 0.0)
    except Exception:
        return False


async def _await(aw: Awaitable[Any]) -> Any:
    return await aw


def limits_from_config(cfg: BrainConfig, policy_cap: float | None = None) -> gr.Limits:
    """Limits from `body` and `battery` config; the axis cap is max_axis, lowered only by a
    policy_cap read from the bridge INFO (never by a number built in here). ValueError when
    invalid (the caller then refuses motion: invalid_config)."""
    return gr.Limits(
        axis_cap=gr.effective_axis_cap(cfg.body.max_axis, policy_cap),
        max_burst_s=cfg.body.max_burst_s,
        warn_pct=cfg.battery.warn_pct,
        dock_pct=cfg.battery.dock_pct,
        hard_pct=cfg.battery.hard_pct,
    )


def parse_battery(d: dict[str, Any] | None) -> tuple[float | None, bool | None]:
    """(percent, charging) from the bridge's BATTERY event dict ``{"percent": n, "charging": 0|1,
    ...}`` or the INFO ``battery`` object. Anything that is not a plain number is unknown."""
    if d is None:
        return None, None
    pct_raw = d.get("percent")
    pct: float | None = None
    if isinstance(pct_raw, (int, float)) and not isinstance(pct_raw, bool):
        if math.isfinite(pct_raw) and 0 <= pct_raw <= 100:
            pct = float(pct_raw)
    ch_raw = d.get("charging")
    charging: bool | None = None
    if isinstance(ch_raw, (bool, int)) and ch_raw in (0, 1):
        charging = bool(ch_raw)
    return pct, charging


def session_view(state: SessionState) -> gr.SessionView:
    return gr.SessionView(state.value)


class BridgeBodyPort:
    """The bridge-backed BodyPort. Starts halted, in BUILD mode, unarmed (fail-safe)."""

    def __init__(
        self,
        client: BridgeLike,
        cfg: BrainConfig,
        *,
        clock: Clock,
        log: CommandLog,
        policy_cap: float | None = None,
        skills: BodySkills | None = None,
    ) -> None:
        self._client = client
        self._cfg = cfg
        self._clock = clock
        self._log = log
        self._skills = skills if skills is not None else BodySkills()
        self._policy_cap = policy_cap
        self._limits = limits_from_config(cfg, policy_cap)
        self._latch = gr.HaltLatch(True, now_ns=lambda: self._clock.monotonic_ns())
        self._session = SessionState.HALTED
        self._session_id = ""
        self._mode = gr.Mode.BUILD
        self._armed = False
        self._mode_src: Callable[[], tuple[gr.Mode, bool]] | None = None
        self._config_valid = True
        self._preempted = False
        self._calibrated = False
        self._telem_ns: int | None = None
        self._battery_ns: int | None = None  # last BATTERY event the core fed in
        self._info_battery: tuple[float | None, bool | None] = (None, None)
        self._info_battery_ns: int | None = None
        self._battery_stale_flag = False  # INFO battery_stale: the bridge's reading is old
        self._info_docked: bool | None = None
        # dock arrivals for the undock exemption (one exemption per arrival)
        self._dock_last_known: bool | None = None  # the last docked reading that was not unknown
        self._dock_arrival_ns: int | None = None  # when a not-docked (or never known) to docked
        self._dock_arrivals = 0  # how many arrivals were seen: the id of the current one
        self._dock_info_ns: int | None = None  # when an INFO last said docked
        self._vetoes: dict[str, Veto] = {}
        self._origin_vetoes: dict[str, OriginVeto] = {}
        self._request_vetoes: dict[str, RequestVeto] = {}
        self._drive_gate: DriveGate | None = None
        self._gate_turning = False  # a TURN's own rx chunks are booked once, by the TURN
        self._gate_undocking = False  # inside undock(): its forward chunks are come-out
        self._motion_who: tuple[Origin, str | None] | None = None  # the running motion's
        self._origin_watch_task: asyncio.Task[Any] | None = None
        self._origin_stopping = False  # the watcher is inside stop(): never cancel it
        self._fires: Callable[[], int] | None = None
        self._fire_mark: int | None = None
        self._fire_base: int | None = None  # fire count when last seen not halted
        self._busy = False  # one motion of any kind at a time
        self._burst_cm: asyncio.Timeout | None = None
        self._reflex_grant: ReflexGrant | None = None
        self._motion_task: asyncio.Future[Any] | None = None
        self._stopped_in_motion = False
        self._stop_gen = 0  # bumped by every STOP; a skill started before it may not drive after

    # ---- inputs the rest of the core feeds in ----------

    @property
    def axis_cap(self) -> float:
        """The cap the governor enforces; the link client is built with the same value."""
        return self._limits.axis_cap

    @property
    def halted(self) -> bool:
        return self._latch.halted

    def set_session(self, state: SessionState, session_id: str = "") -> None:
        self._session = state
        self._session_id = clean_id(session_id)

    def set_mode(self, mode: gr.Mode, *, armed: bool) -> None:
        """Fixed mode and arming (sim rigs and tests); replaces any live mode source."""
        self._mode_src = None
        self._mode = mode
        self._armed = armed

    def set_mode_source(self, source: Callable[[], tuple[gr.Mode, bool]] | None) -> None:
        """Live mode and arming (an arm-token checker, not in this repo), read at every view. A
        source that raises is BUILD and unarmed (fail-safe)."""
        self._mode_src = source

    def set_fire_counter(self, counter: Callable[[], int] | None) -> None:
        """EmergencyStop.fire_count, read-only: the port's halted flag follows a
        STOP of the dedicated line only on the next Reflexes tick, this count at once.  Without
        it the port never clears a bridge STOP latch."""
        self._fires = counter
        self._fire_base = self._fire_count_now()

    def _fire_count_now(self) -> int | None:
        try:
            return None if self._fires is None else int(self._fires())
        except Exception:
            return None

    async def _ensure_clean_point(self) -> None:
        """The first drive of a connection (or after a broken provenance) has no clean
        point, so the dock after it could never be proven.  The explicit zero DRIVE (the same
        frame a drive opens with after any STOP; it moves nothing) is that point; its own
        failure is left to the drive, which fails the same way."""
        known = getattr(self._client, "clean_point_known", None)
        clear = getattr(self._client, "clear_stop_latch", None)
        if known is False and clear is not None:
            with contextlib.suppress(BridgeError):
                await clear()

    def _mark_fires(self) -> None:
        """The emergency fire count when a drive starts: any fire since is a STOP that is not
        this drive's own end."""
        self._fire_mark = self._fire_count_now()

    def _fires_clear(self) -> bool:
        """False when the EmergencyStop fired since the port last saw it not halted (wiring
        or the last owner resume), whatever the halted flag says: it follows only on the next
        Reflexes tick (250 ms).  Then nothing is cleared and nothing is driven.  A port with no
        counter wired is as before.  On True the drive's fire mark is set."""
        if self._fires is None:
            self._fire_mark = None
            return True
        now = self._fire_count_now()
        if now is None or (self._fire_base is not None and now != self._fire_base):
            return False
        self._fire_mark = now
        return True

    def _mode_armed(self) -> tuple[gr.Mode, bool]:
        src = self._mode_src
        if src is None:
            return self._mode, self._armed
        try:
            mode, armed = src()
        except Exception:
            return gr.Mode.BUILD, False
        return mode, armed is True

    async def _settle_arming(self) -> None:
        """Before a motion decision: let a pending arm-token check (run off the loop by the
        source) finish, so the first request after arming sees the verdict. Only
        this motion request waits (bounded by the source); the loop, STOP and status never do."""
        settle = getattr(self._mode_src, "settle", None)
        if settle is None:
            return
        try:
            await settle()
        except Exception:  # noqa: S110  (the view decides: an unsettled check is unarmed)
            pass

    def set_config_valid(self, valid: bool) -> None:
        self._config_valid = valid

    def set_preempted(self, preempted: bool) -> None:
        self._preempted = preempted

    def set_calibrated(self, calibrated: bool) -> None:
        self._calibrated = calibrated

    def note_telemetry(self) -> None:
        """A telemetry frame arrived now."""
        self._telem_ns = self._clock.monotonic_ns()

    def note_battery(self) -> None:
        """A BATTERY event arrived now (the client keeps the value, not its age). A fresh event
        also overrides an earlier INFO `battery_stale`."""
        self._battery_ns = self._clock.monotonic_ns()
        self._battery_stale_flag = False

    def note_info(self, doc: dict[str, Any]) -> None:
        """Take what the bridge INFO document says: battery, dock state, policy_cap.
        INFO `battery_stale: true` makes the battery unknown until a fresh BATTERY event."""
        if "battery_stale" in doc:
            self._battery_stale_flag = bool(doc.get("battery_stale"))
        bat: Any = doc.get("battery")
        if isinstance(bat, dict):
            self._info_battery = parse_battery(cast("dict[str, Any]", bat))
            self._info_battery_ns = self._clock.monotonic_ns()
        dock: Any = doc.get("dock")
        if isinstance(dock, dict):
            st: Any = cast("dict[str, Any]", dock).get("state")
            self._info_docked = {1: True, 2: False}.get(st) if isinstance(st, int) else None
            if self._info_docked is True:
                self._dock_info_ns = self._clock.monotonic_ns()
        cap = doc.get("policy_cap")
        if isinstance(cap, (int, float)) and not isinstance(cap, bool):
            try:
                self._limits = limits_from_config(self._cfg, float(cap))
                self._policy_cap = float(cap)
            except ValueError:
                self._config_valid = False  # an unusable cap from the bridge: no motion

    def _check_veto_name(self, name: str) -> None:
        if not _VETO_NAME.match(name):
            raise ValueError("veto name must be lower_snake, at most 32 characters")
        if name in self._vetoes or name in self._origin_vetoes or name in self._request_vetoes:
            raise ValueError(f"veto {name!r} is already registered")

    def add_veto(self, name: str, active: Veto) -> None:
        self._check_veto_name(name)
        self._vetoes[name] = active

    def add_request_veto(self, name: str, active: RequestVeto) -> None:
        """A veto that sees the whole motion request (the motion guard's hook). One that is on,
        or raises, refuses that request; it never sees STOP."""
        self._check_veto_name(name)
        self._request_vetoes[name] = active

    def remove_request_veto(self, name: str) -> None:
        self._request_vetoes.pop(name, None)

    def request_vetoes_on(self, req: gr.MotionRequest) -> tuple[str, ...]:
        """Request vetoes that refuse `req`; one that raises refuses (fail closed)."""
        out: list[str] = []
        for name, fn in list(self._request_vetoes.items()):
            try:
                on = bool(fn(req))
            except Exception:
                on = True
            if on:
                out.append(name)
        return tuple(out)

    def _numbers_ok(self, ly: Any, rx: Any, duration_s: Any) -> bool:
        """The governor's own number checks for a DRIVE (axis cap, 0 < duration <= max burst)."""
        try:
            nums = (float(ly), float(rx), float(duration_s))
        except Exception:  # not a number
            return False
        if isinstance(ly, bool) or isinstance(rx, bool) or isinstance(duration_s, bool):
            return False
        if not all(math.isfinite(x) for x in nums):
            return False
        cap = self._limits.axis_cap + gr.AXIS_EPS
        return (
            abs(nums[0]) <= cap
            and abs(nums[1]) <= cap
            and 0.0 < nums[2] <= self._limits.max_burst_s
        )

    def set_drive_gate(self, gate: DriveGate | None) -> None:
        """Install a drive gate on every motion that reaches this port: the gate judges each
        translating drive frame and undock chunk and books every pivot, and its request veto
        (named `gate.veto_name`) refuses any translating DRIVE its fresh verdict does not cover.
        STOP, zero frames, the dock and the stop-latch clear never pass it. None removes it."""
        old = self._drive_gate
        if old is not None:
            self.remove_request_veto(old.veto_name)
            self._drive_gate = None
        if gate is not None:
            self.add_request_veto(gate.veto_name, gate.request_active)
            self._drive_gate = gate

    @property
    def drive_gate_name(self) -> str | None:
        """The installed drive gate's veto name, None when none is installed. Read-only, for
        status."""
        gate = self._drive_gate
        try:
            return None if gate is None else str(gate.veto_name)
        except Exception:
            return None

    def add_origin_veto(self, name: str, active: OriginVeto) -> None:
        """A veto that sees each motion's origin and channel."""
        self._check_veto_name(name)
        self._origin_vetoes[name] = active

    def remove_origin_veto(self, name: str) -> None:
        self._origin_vetoes.pop(name, None)

    def origin_vetoes_on(self, origin: Origin, channel: str | None) -> tuple[str, ...]:
        """Origin vetoes that are on for (origin, channel); one that raises is on (fail closed)."""
        out: list[str] = []
        for name, fn in list(self._origin_vetoes.items()):
            try:
                on = bool(fn(origin, channel))
            except Exception:
                on = True
            if on:
                out.append(name)
        return tuple(out)

    def remove_veto(self, name: str) -> None:
        self._vetoes.pop(name, None)

    def active_vetoes(self) -> tuple[str, ...]:
        """Names of vetoes that are active; a veto that raises counts as active (fail closed)."""
        out: list[str] = []
        for name, fn in self._vetoes.items():
            try:
                on = bool(fn())
            except Exception:
                on = True
            if on:
                out.append(name)
        return tuple(out)

    def resume(self, origin: Origin, *, console: bool = False) -> bool:
        """Clear the halted latch; only an owner-tier origin or the owner's console may. Never
        from inside a voice turn: a resume re-enables motion LATER, outside the turn and its
        marker, so a voice resume changes nothing."""
        if in_voice_turn():
            return False
        cleared = self._latch.clear(origin, console=console)
        if cleared:
            self._fire_base = self._fire_count_now()  # seen not halted, from here
        return cleared

    # ---- view and state ----------

    def _view(self, latch: gr.LatchView | None = None) -> gr.BodyView:
        """`latch`: a snapshot already taken (state() passes its own, so halted is one read)."""
        c = self._client
        pct, charging = self._battery_reading()
        ds = c.dock_state().get("state")
        docked: bool | None = {1: True, 2: False}.get(ds) if isinstance(ds, int) else None
        if docked is None:
            docked = self._info_docked
        self._note_dock_reading(docked)
        age: float | None = None
        if self._telem_ns is not None:
            age = max(0.0, (self._clock.monotonic_ns() - self._telem_ns) / _NS)
        mode, armed = self._mode_armed()
        return gr.BodyView(
            halted=self._latch.halted if latch is None else latch.halted,
            session=session_view(self._session),
            mode=mode,
            armed=armed,
            config_valid=self._config_valid,
            link_up=c.state is ClientState.CONNECTED,
            telemetry_age_s=age,
            lease_held=c.lease_id is not None,
            preempted=self._preempted,
            calibrated=self._calibrated,
            battery_pct=pct,
            charging=charging,
            docked=docked,
            vetoes=self.active_vetoes(),
        )

    def _note_dock_reading(self, docked: bool | None) -> None:
        """A docked reading after a not-docked one (or the first known one) is a dock
        arrival; an unknown reading changes nothing. A reading that sticks at docked never makes a
        new arrival, so it can never give a second undock exemption. Never raises."""
        with contextlib.suppress(Exception):
            if docked is None:
                return
            if docked is True and self._dock_last_known is not True:
                self._dock_arrival_ns = self._clock.monotonic_ns()
                self._dock_arrivals += 1
            self._dock_last_known = docked

    def _dock_reading_recent(self) -> bool:
        """The docked reading is recent: a fresh BATTERY reading says charging, or an
        INFO said docked, or the arrival was seen, within DOCK_READING_FRESH_S. Never raises."""
        try:
            _, charging = self._battery_reading()  # (None, None) when the reading is old
            if charging is True:
                return True
            now = self._clock.monotonic_ns()
            for stamp in (self._dock_info_ns, self._dock_arrival_ns):
                if stamp is not None and 0 <= now - stamp <= DOCK_READING_FRESH_S * _NS:
                    return True
        except Exception:
            return False
        return False

    def _fresh(self, stamp_ns: int | None) -> bool:
        if stamp_ns is None:
            return False
        age = (self._clock.monotonic_ns() - stamp_ns) / _NS
        return 0.0 <= age <= self._limits.stale_telemetry_s

    def _battery_fresh(self, stamp_ns: int | None) -> bool:
        if stamp_ns is None:
            return False
        age = (self._clock.monotonic_ns() - stamp_ns) / _NS
        return 0.0 <= age <= self._cfg.battery.stale_after_s

    def _battery_reading(self) -> tuple[float | None, bool | None]:
        """The battery, or (None, None) when it is old: its own window (`battery.stale_after_s`,
        above the bridge's ~10 s BATTERY cadence), and never when the bridge says its reading is
        stale (unknown refuses non-dock motion)."""
        if self._battery_stale_flag:
            return None, None
        if self._battery_fresh(self._battery_ns):
            got = parse_battery(self._client.battery())
            if got != (None, None):
                return got
        if self._battery_fresh(self._info_battery_ns):
            return self._info_battery
        return None, None

    def state(self) -> BodyState:
        latch = self._latch.snapshot()  # one read: BodyState.halted == latch.halted always
        v = self._view(latch)
        return BodyState(
            battery_pct=v.battery_pct,
            charging=v.charging,
            docked=v.docked,
            link_up=v.link_up,
            lease_held=v.lease_held,
            halted=v.halted,
            session=v.session.value,
            telemetry_age_s=v.telemetry_age_s,
            no_motion_reasons=gr.state_reasons(v, self._limits, gr.CommandKind.DRIVE),
            vetoes=v.vetoes,
            latch=latch,
        )

    # ---- the gate ----------

    def bind_reflex_grant(self, grant: ReflexGrant) -> None:
        """Bind the one grant the battery-floor reflex will present. Once: a second, different
        grant is refused (ValueError), so nothing can swap it later."""
        if not isinstance(grant, ReflexGrant):
            raise ValueError("a reflex grant must be a ReflexGrant")
        if self._reflex_grant is not None and self._reflex_grant is not grant:
            raise ValueError("a reflex grant is already bound to this port")
        self._reflex_grant = grant

    def _is_reflex(self, grant: ReflexGrant | None) -> bool:
        return grant is not None and grant is self._reflex_grant

    def _gate(self, req: gr.MotionRequest, task_id: str, expected_s: float) -> gr.Decision:
        """Decide, then write the decision (and, when allowed, the start) to the CommandLog.
        An allowed motion that cannot be logged is refused."""
        channel = _MOTION_CHANNEL.get()
        view = self._view()
        if req.kind in gr.MOTION_KINDS:
            extra = self.origin_vetoes_on(req.origin, channel) + self.request_vetoes_on(req)
            if extra:
                view = replace(view, vetoes=view.vetoes + extra)
        dec = gr.decide(req, view, self._limits)
        if dec.allowed and req.kind in gr.MOTION_KINDS and voice_motion_blocked():
            dec = _refused(req.kind, VOICE_MOTION_OFF)  # in front of the rest; none is removed
        if dec.allowed and self._busy and req.kind in gr.MOTION_KINDS:
            dec = _refused(req.kind, BURST_ACTIVE)
        try:
            self._append(PHASE_DECISION, req, dec, task_id, expected_s)
            if dec.allowed:
                self._append(PHASE_START, req, dec, task_id, expected_s)
        except OSError:
            if dec.allowed:
                return _refused(req.kind, COMMAND_LOG_UNWRITABLE)
        if dec.allowed and req.kind in gr.MOTION_KINDS:
            if not self._start_origin_watch(req.origin, channel):
                self._end(req, dec, task_id, expected_s, False, ORIGIN_WATCH_UNAVAILABLE)
                return _refused(req.kind, ORIGIN_WATCH_UNAVAILABLE)
            self._busy = True  # the caller clears it when the motion ends
            self._stopped_in_motion = False
            self._motion_who = (req.origin, channel)
        return dec

    def _start_origin_watch(self, origin: Origin, channel: str | None) -> bool:
        """Watch the origin vetoes while this motion runs; only when one is registered (nothing
        to poll otherwise). False when the watcher cannot start (the motion is refused)."""
        if not self._origin_vetoes:
            return True
        self._origin_stopping = False
        try:
            self._origin_watch_task = spawn(
                "body.origin_veto_watch", self._origin_watch(origin, channel)
            )
        except Exception:
            return False
        return True

    async def _origin_watch(self, origin: Origin, channel: str | None) -> None:
        """STOP the running motion once an origin veto turns on for its (origin, channel)."""
        while True:
            await self._clock.sleep(ORIGIN_VETO_POLL_S)
            if not self._busy:
                return
            names = self.origin_vetoes_on(origin, channel)
            if names:
                self._origin_stopping = True
                await self.stop(f"veto_{names[0]}")
                return

    def _end_origin_watch(self) -> None:
        """The motion ended: the watcher goes too, unless it is already sending the STOP."""
        self._motion_who = None
        task, self._origin_watch_task = self._origin_watch_task, None
        if task is not None and not task.done() and not self._origin_stopping:
            task.cancel()

    def _append(
        self,
        phase: str,
        req: gr.MotionRequest,
        dec: gr.Decision,
        task_id: str,
        expected_s: float,
        *,
        ok: bool | None = None,
        detail: str = "",
    ) -> None:
        self._log.append(
            phase=phase,
            kind=req.kind.value,
            origin=req.origin.value,
            session_id=self._session_id,
            task_id=task_id,
            expected_duration_s=expected_s if math.isfinite(expected_s) else 0.0,
            allowed=dec.allowed,
            reason=dec.reason,
            reasons=dec.reasons,
            notes=dec.notes,
            ly=dec.ly,
            rx=dec.rx,
            degrees=dec.degrees,
            ok=ok,
            detail=detail,
        )

    def _end(
        self,
        req: gr.MotionRequest,
        dec: gr.Decision,
        task_id: str,
        expected_s: float,
        ok: bool,
        detail: str,
    ) -> None:
        if req.kind in gr.MOTION_KINDS:
            self._end_origin_watch()
        # the command already ended; a lost END only widens the monitor's window
        with contextlib.suppress(Exception):
            self._append(PHASE_END, req, dec, task_id, expected_s, ok=ok, detail=detail)

    # ---- commands ----------

    async def drive(
        self, ly: float, rx: float, duration_s: float, *, origin: Origin, task_id: str
    ) -> BurstResult:
        await self._settle_arming()
        gate, step, pivot = self._drive_gate, None, False
        if gate is not None and not _zero_frame(ly, rx):  # a zero frame is never judged
            if _pivot_frame(ly, rx):
                pivot = True  # booked after it ran; the gate never restricts a pivot
                with contextlib.suppress(Exception):
                    await gate.pivot(origin=origin, task_id=task_id)
            elif not self._numbers_ok(ly, rx, duration_s):
                # the governor refuses it as asked: a clamp must never make it valid
                step = GateStep(False, reason="guard_bad_input")
            else:
                try:
                    step = await gate.judge(ly, rx, duration_s, origin=origin, task_id=task_id)
                except Exception:
                    step = GateStep(False, reason="guard_error")  # the request veto refuses
                if step.allowed:  # never faster, farther or longer than asked
                    ly, rx, duration_s = step.ly, step.rx, step.duration_s
        ran = False
        try:
            req = gr.MotionRequest(
                gr.CommandKind.DRIVE, origin, ly=ly, rx=rx, duration_s=duration_s
            )
            dec = self._gate(req, task_id, duration_s)
            if not dec.allowed:
                return BurstResult(ok=False, decision=dec, reason=dec.reason)
            ran = True  # from here a frame may have gone out: the gate books the step
            res = await self._drive_allowed(req, dec, task_id, duration_s)
        finally:
            if gate is not None and step is not None:
                with contextlib.suppress(Exception):
                    gate.sent(step, ran=ran)
            if gate is not None and pivot and ran:
                with contextlib.suppress(Exception):
                    gate.pivoted(None)  # rx frames: the angle is not known
        if res.ok and step is not None and step.clamped:
            res = replace(res, reason=GUARD_CLAMPED)  # ok, but shorter or slower than asked
        return res

    async def _drive_allowed(
        self, req: gr.MotionRequest, dec: gr.Decision, task_id: str, duration_s: float
    ) -> BurstResult:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        reason, error, ok = "", "", True
        try:
            try:
                async with asyncio.timeout(dec.duration_s) as cm:
                    self._burst_cm = cm
                    if not self._fires_clear():
                        raise _MotionStopped  # an emergency fired, halted not yet set
                    await self._ensure_clean_point()
                    await self._client.drive(
                        dec.ly,
                        dec.rx,
                        ttl_ms=self._cfg.body.ttl_ms,
                        hz=self._cfg.body.refresh_hz,
                    )
            except TimeoutError:
                pass  # the burst ran its length (or stop() ended it early)
            except _MotionStopped:
                ok, reason = False, STOPPED
            except BridgeError as exc:
                ok, reason, error = False, exc.reason or BRIDGE_ERROR, str(exc)
            except ValueError as exc:
                ok, reason, error = False, BRIDGE_ERROR, str(exc)
            if ok and self._stopped_in_motion:
                ok, reason = False, STOPPED
        finally:
            self._busy = False
            self._burst_cm = None
            self._end(req, dec, task_id, duration_s, ok, reason or "done")
        return BurstResult(
            ok=ok, decision=dec, reason=reason, error=error, elapsed_s=loop.time() - t0
        )

    async def stop(self, reason: str, *, origin: Origin = Origin.SYSTEM) -> bool:
        """STOP. Never refused, never gated, never waits for the log. True when a link took it.

        The latch is set (no await, nothing to fail), then client.stop() is sent before anything
        else; every later step has its own try so none can prevent, delay or fail the stop."""
        busy, cm, task = self._busy, self._burst_cm, self._motion_task
        self._stop_gen += 1  # no skill started before this may send another chunk
        try:
            self._latch.trip(clean_id(reason) or "stop", origin)
        except Exception:
            with contextlib.suppress(Exception):  # the link STOP below goes out whatever happens
                self._latch.trip("stop", origin)
        sent = False
        try:
            sent = bool(await self._client.stop())
        except Exception:
            sent = False
        finally:
            self._after_stop(reason, origin, sent, busy, cm, task)
        return sent

    def _after_stop(
        self,
        reason: str,
        origin: Origin,
        sent: bool,
        busy: bool,
        cm: asyncio.Timeout | None,
        task: asyncio.Future[Any] | None,
    ) -> None:
        """Bookkeeping after the stop went out; each step is isolated and none may raise."""
        if busy:
            self._stopped_in_motion = True
        if cm is not None:
            # raises when the Timeout is already expiring or expired: the burst is ending anyway
            with contextlib.suppress(Exception):
                cm.reschedule(asyncio.get_running_loop().time())  # end the burst now
        if task is not None:
            # a turn, undock or dock in flight must not send another frame
            with contextlib.suppress(Exception):
                task.cancel()
        with contextlib.suppress(Exception):  # a stop that cannot be logged is still a stop
            self._log.append(
                phase=PHASE_STOP,
                kind=gr.CommandKind.STOP.value,
                origin=origin.value,
                session_id=self._session_id,
                allowed=True,
                reason=gr.STOP_ALWAYS_ALLOWED,
                ok=sent,
                detail=reason,
            )

    async def skill_drive(self, ly: float, rx: float, duration_s: float) -> None:
        """One motion chunk of a running skill (turn, undock): the only way a skill drives.
        Refused (BodyRefused) outside a skill, after any STOP since the skill started, while the
        halted latch is set, and for a non-finite or over-cap setpoint, so a hook that swallows
        the STOP's CancelledError still cannot send another frame. The chunk lasts at most
        max_burst_s and a STOP ends it early."""
        gen = _SKILL_GEN.get()
        if gen is None:
            raise BodyRefused(NOT_IN_SKILL)
        if self._latch.halted or gen != self._stop_gen:
            raise BodyRefused(STOPPED)
        try:
            finite = all(math.isfinite(v) for v in (ly, rx, duration_s))
        except TypeError:  # not a number
            finite = False
        if not finite:
            raise BodyRefused(INVALID_CHUNK)
        cap = self._limits.axis_cap + 1e-9
        if abs(ly) > cap or abs(rx) > cap or duration_s <= 0.0:
            raise BodyRefused(INVALID_CHUNK)
        secs = min(float(duration_s), self._limits.max_burst_s)
        gate, step, pivot = self._drive_gate, None, False
        if gate is not None and not _zero_frame(ly, rx):
            ly, rx, secs, step, pivot = await self._gate_chunk(gate, ly, rx, secs)
            if self._latch.halted or gen != self._stop_gen:  # a STOP while it was judged
                if step is not None:
                    with contextlib.suppress(Exception):
                        gate.sent(step, ran=False)
                raise BodyRefused(STOPPED)
        try:
            await self._skill_chunk(ly, rx, secs)
        finally:
            if gate is not None and step is not None:
                with contextlib.suppress(Exception):
                    gate.sent(step, ran=True)
            if gate is not None and pivot:
                with contextlib.suppress(Exception):
                    gate.pivoted(None)
        if gen != self._stop_gen:
            raise BodyRefused(STOPPED)

    async def _gate_chunk(
        self, gate: DriveGate, ly: float, rx: float, secs: float
    ) -> tuple[float, float, float, GateStep | None, bool]:
        """The drive gate for one skill chunk: a translating chunk is judged (refused:
        BodyRefused with the gate's reason; clamped: sent slower or shorter), an arc is refused,
        and a pivot chunk outside a TURN (a TURN books itself once) is booked after it ran."""
        who = self._motion_who
        origin = who[0] if who is not None else Origin.SYSTEM
        if ly != 0.0 and rx != 0.0:
            raise BodyRefused(GUARD_ARC)
        if ly == 0.0:  # rx only
            if self._gate_turning:
                return ly, rx, secs, None, False
            with contextlib.suppress(Exception):
                await gate.pivot(origin=origin, task_id="skill_chunk")
            return ly, rx, secs, None, True
        # only the running undock's forward chunks are offered as come-out
        undock = self._gate_undocking and ly > 0.0
        try:
            step = await gate.judge(
                ly, 0.0, secs, origin=origin, task_id="skill_chunk", undock=undock
            )
        except Exception:
            step = GateStep(False, reason="guard_error")
        if not step.allowed:
            raise BodyRefused(step.reason or "veto_guard")
        return step.ly, 0.0, step.duration_s, step, False

    async def _skill_chunk(self, ly: float, rx: float, secs: float) -> None:
        try:
            async with asyncio.timeout(secs) as cm:
                self._burst_cm = cm
                if not self._fires_clear():
                    raise BodyRefused(STOPPED)  # an emergency fired
                await self._ensure_clean_point()
                await self._client.drive(
                    float(ly),
                    float(rx),
                    ttl_ms=self._cfg.body.ttl_ms,
                    hz=self._cfg.body.refresh_hz,
                )
        except TimeoutError:
            pass  # the chunk ran its length (or stop() ended it early)
        finally:
            self._burst_cm = None

    async def _run_skill(self, coro: Awaitable[Any]) -> Any:
        """Run a skill as a task STOP can cancel; raises _MotionStopped when it was cancelled."""
        token = _SKILL_GEN.set(self._stop_gen)
        try:
            # context is copied at creation, so the generation stamp reaches the task
            task = spawn("body.skill", _await(coro))
        finally:
            _SKILL_GEN.reset(token)
        self._motion_task = task
        try:
            await asyncio.wait({task})
        finally:
            if not task.done():
                task.cancel()
            self._motion_task = None
        if task.cancelled():
            raise _MotionStopped
        return task.result()

    def _latch_clear_refusal(self) -> str:
        """ "" when this port may clear the bridge's STOP latch for the dock in flight, else the
        first reason it may not (the governor already allowed this dock).  Every drive ends with
        its own STOP, which latches the bridge; the client's dock() never clears that, so
        the caller that owns the decision does, once, and only when a STOP by anyone else would
        have been seen and would have halted this core."""
        if self._latch.halted:
            return "core_halted"
        if self.active_vetoes():
            return "veto_active"
        who = self._motion_who
        if who is not None and self.origin_vetoes_on(*who):
            return "veto_active"
        now = self._fire_count_now()
        if now is None or self._fire_mark is None or now != self._fire_mark:
            return "emergency_fired_or_unknown"
        proven = getattr(self._client, "own_drive_stop_proven", None)
        if proven is None or not proven():
            return "latch_not_proven_own"
        if self._client.lease_id is None:
            return "no_lease"
        if self._client.state is not ClientState.CONNECTED:
            return "link_down"
        return ""

    async def _dock_action(self) -> dict[str, Any]:
        """The dock ACTION; on the refusal ``stop_latched`` ONE zero-DRIVE clear and ONE retry,
        only when `_latch_clear_refusal` finds nothing against it.  A STOP during or after the
        clear wins: no further ACTION (the skill task is cancelled by it, and the generation is
        re-checked)."""
        gen = _SKILL_GEN.get()
        try:
            return await self._client.dock()
        except BridgeError as exc:
            if (exc.reason or str(exc)) != STOP_LATCHED:
                raise
            # the bridge confirms the drive end's stop after its zero write, and the refusal of
            # this ACTION can come first: wait (bounded, on the event) for the owed confirmation
            wait = getattr(self._client, "wait_own_drive_stop", None)
            if wait is not None:
                with contextlib.suppress(Exception):
                    await wait(OWN_STOP_WAIT_S)
            why = self._latch_clear_refusal()
            if why:
                raise BridgeError(
                    f"{STOP_LATCHED}: not cleared ({why})", reason=STOP_LATCHED
                ) from exc
        clear = getattr(self._client, "clear_stop_latch", None)
        if clear is None:
            raise BridgeError(f"{STOP_LATCHED}: not cleared (no_clear)", reason=STOP_LATCHED)
        try:
            await clear()
        except BridgeError as exc:
            raise BridgeError(
                f"{STOP_LATCHED}: clear refused ({exc})", reason=STOP_LATCHED
            ) from exc
        if self._latch.halted or gen != self._stop_gen or self._fire_count_now() != self._fire_mark:
            raise _MotionStopped
        return await self._client.dock()

    async def dock(
        self, *, origin: Origin, task_id: str, grant: ReflexGrant | None = None
    ) -> ActionResult:
        # The dock ACTION is the robot's own homing; it moves an unknown distance and is not
        # judged or booked by the drive gate. Known limit, kept on purpose: booking it as unknown
        # motion would make everything the guard remembers about position unknown.
        await self._settle_arming()
        # only the bound grant marks the battery-floor reflex; the task id never does
        req = gr.MotionRequest(gr.CommandKind.DOCK, origin, reflex=self._is_reflex(grant))
        expected = self._cfg.battery.dock_timeout_s
        dec = self._gate(req, task_id, expected)
        if not dec.allowed:
            return ActionResult(ok=False, decision=dec, reason=dec.reason)
        ok, reason, error = True, "", ""
        try:
            await self._run_skill(self._dock_action())
            if self._stopped_in_motion:
                ok, reason = False, STOPPED
        except _MotionStopped:
            ok, reason = False, STOPPED
        except BridgeError as exc:
            ok, reason, error = False, exc.reason or BRIDGE_ERROR, str(exc)
        finally:
            self._busy = False
            self._end(req, dec, task_id, expected, ok, reason or "done")
        return ActionResult(ok=ok, decision=dec, reason=reason, error=error)

    async def _fresh_dock_info(self) -> None:
        """The bridge sends its dock state only on a change, so one lost on the way leaves no
        recent docked reading and the come-out is refused. When there is no recent docked reading,
        ONE fresh INFO read (the client's `status()`) is taken and noted like any INFO. Bounded;
        never raises."""
        with contextlib.suppress(Exception):
            if self._view().docked is True and self._dock_reading_recent():
                return
            status: Any = getattr(self._client, "status", None)
            if not callable(status):
                return
            read = cast("Callable[[], Awaitable[Any]]", status)
            doc: Any = await asyncio.wait_for(read(), DOCK_INFO_READ_S)
            dock: Any = cast("dict[str, Any]", doc).get("dock") if isinstance(doc, dict) else None
            if isinstance(dock, dict):
                self.note_info({"dock": dict(cast("dict[str, Any]", dock))})

    async def undock(self, *, origin: Origin, task_id: str) -> ActionResult:
        await self._settle_arming()
        if self._drive_gate is not None:  # a dock state event may have been lost
            await self._fresh_dock_info()
        req = gr.MotionRequest(gr.CommandKind.UNDOCK, origin)
        expected = self._undock_expected_s()
        dec = self._gate(req, task_id, expected)
        if not dec.allowed:
            return ActionResult(ok=False, decision=dec, reason=dec.reason)
        hook = self._skills.undock
        if hook is None:
            self._busy = False
            self._end(req, dec, task_id, 0.0, False, SKILL_UNAVAILABLE)
            return ActionResult(ok=False, decision=dec, reason=SKILL_UNAVAILABLE)
        ok, reason, error = True, "", ""
        gate = self._drive_gate
        if gate is not None:  # the come-out is exempt only if it starts docked
            with contextlib.suppress(Exception):
                # docked by a recent reading, and which dock arrival it is (one exemption each)
                docked = self._view().docked is True and self._dock_reading_recent()
                arrival = self._dock_arrivals if self._dock_arrivals > 0 else None
                gate.begin_undock(docked, arrival)
        self._gate_undocking = True
        try:
            await self._run_skill(hook())
            if self._stopped_in_motion:
                ok, reason = False, STOPPED
        except _MotionStopped:
            ok, reason = False, STOPPED
        except BodyRefused as exc:  # a chunk refused after a STOP or over the cap
            ok, reason = False, exc.reason
        except BridgeError as exc:
            ok, reason, error = False, exc.reason or BRIDGE_ERROR, str(exc)
        finally:
            self._gate_undocking = False
            if gate is not None:
                with contextlib.suppress(Exception):
                    gate.end_undock()
            self._busy = False
            # the END is written here, after the whole plan and the undocked-reading wait
            self._end(req, dec, task_id, expected, ok, reason or "done")
        return ActionResult(ok=ok, decision=dec, reason=reason, error=error)

    def _undock_expected_s(self) -> float:
        """The monitor window of an undock: the skill's whole plan when it can say (a multi-burst
        exit runs past one max burst + the monitor's settle), else one max burst."""
        planner = self._skills.undock_seconds
        if planner is not None:
            try:
                secs = float(planner())
            except Exception:
                secs = -1.0
            if math.isfinite(secs) and secs > 0.0:
                return secs
        return self._limits.max_burst_s

    async def turn_toward(self, degrees: float, *, origin: Origin, task_id: str) -> ActionResult:
        await self._settle_arming()
        gate = self._drive_gate
        if gate is not None:  # the gate sees a pivot too; it never refuses one
            with contextlib.suppress(Exception):
                await gate.pivot(origin=origin, task_id=task_id)
        req = gr.MotionRequest(gr.CommandKind.TURN, origin, degrees=degrees)
        expected = self._turn_expected_s(degrees)
        dec = self._gate(req, task_id, expected)
        if not dec.allowed:
            return ActionResult(ok=False, decision=dec, reason=dec.reason)
        hook = self._skills.turn
        if hook is None:
            self._busy = False
            self._end(req, dec, task_id, expected, False, SKILL_UNAVAILABLE)
            return ActionResult(ok=False, decision=dec, reason=SKILL_UNAVAILABLE)
        ok, reason, error = True, "", ""
        self._gate_turning = True
        try:
            await self._run_skill(hook(dec.degrees))
            if self._stopped_in_motion:
                ok, reason = False, STOPPED
        except _MotionStopped:
            ok, reason = False, STOPPED
        except BodyRefused as exc:  # a chunk refused after a STOP or over the cap
            ok, reason = False, exc.reason
        except BridgeError as exc:
            ok, reason, error = False, exc.reason or BRIDGE_ERROR, str(exc)
        finally:
            self._gate_turning = False
            self._busy = False
            self._end(req, dec, task_id, expected, ok, reason or "done")
            if gate is not None:
                with contextlib.suppress(Exception):
                    self._book_turn(gate, dec.degrees, ok)
        return ActionResult(ok=ok, decision=dec, reason=reason, error=error)

    def _book_turn(self, gate: DriveGate, degrees: float, ok: bool) -> None:
        """Book what the skill REALLY turned. It turns whole calibrated pulses (a request can
        round to a larger pulse), so a finished turn is booked pulse by pulse at its planned
        angle. A turn that did not finish, or whose plan is not known, is booked as an unknown
        angle (any heading)."""
        plan: tuple[int, float] | None = None
        planner = self._skills.turn_plan
        if ok and planner is not None:
            try:
                got = planner(float(degrees))
                if got is not None:
                    pulses, per = int(got[0]), float(got[1])
                    if 1 <= pulses and math.isfinite(per) and per != 0.0:
                        plan = (pulses, per)
            except Exception:
                plan = None
        if plan is None:
            gate.pivoted(None)
        else:
            gate.pivoted_pulses(*plan)

    def _turn_expected_s(self, degrees: float) -> float:
        """Upper bound for the monitor window: the skill's planned pulses x (hold + settle) when
        it can say, else one max-length burst per TURN_CHUNK_DEG."""
        try:
            finite = math.isfinite(degrees)
        except TypeError:  # not a number: the governor refuses it
            finite = False
        if not finite:
            return 0.0
        planner = self._skills.turn_seconds
        if planner is not None:
            try:
                secs = float(planner(float(degrees)))
            except Exception:
                secs = -1.0
            if math.isfinite(secs) and secs >= 0.0:
                return secs
        chunks = max(1, math.ceil(abs(degrees) / TURN_CHUNK_DEG))
        return chunks * self._limits.max_burst_s

    async def look(self, *, origin: Origin, task_id: str) -> Snapshot:
        req = gr.MotionRequest(gr.CommandKind.LOOK, origin)
        dec = self._gate(req, task_id, 0.0)
        if not dec.allowed:
            raise BodyRefused(dec.reason, dec)
        hook = self._skills.look
        if hook is None:
            self._end(req, dec, task_id, 0.0, False, SKILL_UNAVAILABLE)
            raise BodyRefused(SKILL_UNAVAILABLE, dec)
        try:
            snap = await hook()
        except BaseException:
            self._end(req, dec, task_id, 0.0, False, "look_failed")
            raise
        self._end(req, dec, task_id, 0.0, True, "done")
        return snap

    async def express(self, name: str) -> ActionResult:
        """A stub in this version: nothing moves or speaks."""
        try:
            self._log.append(
                phase=PHASE_DECISION,
                kind="express",
                origin=Origin.SYSTEM.value,
                session_id=self._session_id,
                allowed=False,
                reason=EXPRESS_UNAVAILABLE,
                reasons=(EXPRESS_UNAVAILABLE,),
                detail=name,
            )
        except OSError:
            pass
        return ActionResult(ok=False, decision=None, reason=EXPRESS_UNAVAILABLE)


def _refused(kind: gr.CommandKind, reason: str) -> gr.Decision:
    return gr.Decision(
        allowed=False,
        reason=reason,
        reasons=(reason,),
        kind=kind,
        ly=0.0,
        rx=0.0,
        duration_s=0.0,
        degrees=0.0,
        notes=(),
    )
