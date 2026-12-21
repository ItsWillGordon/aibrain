"""Reflexes: watchdog, battery floor, stale-telemetry stop.

Three independent reflexes, none of them going through the bus for a stop:

* `Watchdog`: the loop beats every 50 ms (`run_heartbeat`); a thread checks every 50 ms and, while
  motion is active and the last beat is older than 250 ms, calls `fire(reason)`. Wire `fire` to
  `EmergencyStop.fire`, so the STOP reaches the robot although the loop is stalled. The link's
  setpoint deadman and the lease TTL stay the last line.
* `BatteryFloor` (pure) + `Reflexes.on_battery`: announce at `warn_pct`, dock at `dock_pct`, no
  motion but dock below `hard_pct` (the governor enforces that last part), give up after
  `dock_retries` dock attempts with `needs_human`. `DockPolicy.no_dock_here()` asks to be carried.
* `Reflexes.check_telemetry`: no telemetry for `stale_telemetry_s` (3 s) during motion stops.

`Reflexes` also feeds the port its freshness inputs (`note_telemetry`, `note_battery`) and trips
the port's halted latch after any EmergencyStop burst, so a stop fired from a thread or the socket
also halts the loop side. `WatchedPort` wraps a BodyPort and tells the watchdog when motion starts
and ends. Nothing here clears a halt: only `port.resume` does, from an owner-tier origin.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from aibrain.body import governor_rules as gr
from aibrain.body.port import (
    ActionResult,
    BodyPort,
    BodyState,
    BurstResult,
    ReflexGrant,
    Snapshot,
    limits_from_config,
    parse_battery,
)
from aibrain.core.clock import Clock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Announce, Origin
from aibrain.core.tracing import new_trace_id

TOPIC_ANNOUNCE = "announce"
WATCHDOG_STALE_S = 0.25  # a loop heartbeat older than this, during motion, fires a stop
WATCHDOG_PERIOD_S = 0.05
WATCHDOG_REFIRE_S = 1.0  # a stall that goes on is re-announced to the stop client this often
HEARTBEAT_PERIOD_S = 0.05
TICK_S = 0.25
DOCK_RETRY_AFTER_S = 60.0  # wait after a dock that errored or was refused
DOCK_TIMEOUT_S = 120.0  # one dock attempt lasts this long unless DOCK_STATE says docked (config)
REARM_MARGIN_PCT = 5.0  # a reading must climb this far above warn_pct to re-arm the warning
CARRY_ME_WAIT_S = 300.0  # escalate if nobody responds in 5 minutes
_NS = 1_000_000_000

FLOOR_WARN = "warn"
FLOOR_CRITICAL = "critical"
FLOOR_DOCK = "dock"
FLOOR_NEEDS_HUMAN = "needs_human"

Publish = Callable[[str, Announce], None]


# ---- watchdog ----------


class Watchdog:
    """Heartbeat watchdog. `beat()` is the loop's pulse, `set_motion()` says whether
    anything is moving, `check()` is one test at the clock's now, `start()` runs it in a thread.

    A stall fires once and then every `refire_s` while it lasts; a new beat re-arms it. The
    callback runs on the watchdog thread and must not block (EmergencyStop.fire does not)."""

    def __init__(
        self,
        fire: Callable[[str], None],
        *,
        clock: Clock,
        stale_s: float = WATCHDOG_STALE_S,
        period_s: float = WATCHDOG_PERIOD_S,
        refire_s: float = WATCHDOG_REFIRE_S,
    ) -> None:
        if stale_s <= 0.0 or period_s <= 0.0 or refire_s <= 0.0:
            raise ValueError("stale_s, period_s and refire_s must be positive")
        self._fire = fire
        self._clock = clock
        self._stale_ns = round(stale_s * _NS)
        self._period_s = period_s
        self._refire_ns = round(refire_s * _NS)
        self._beat_ns = clock.monotonic_ns()
        self._motion = False
        self._fired_ns: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def beat(self) -> None:
        self._beat_ns = self._clock.monotonic_ns()

    def set_motion(self, active: bool) -> None:
        self._motion = bool(active)

    @property
    def motion(self) -> bool:
        return self._motion

    def check(self) -> bool:
        """One check; True when it fired. Fires only while motion is active."""
        now = self._clock.monotonic_ns()
        age = now - self._beat_ns
        if age <= self._stale_ns:
            self._fired_ns = None  # the loop beat again: re-arm
            return False
        if not self._motion:
            return False
        if self._fired_ns is not None and now - self._fired_ns < self._refire_ns:
            return False
        self._fired_ns = now
        with contextlib.suppress(Exception):  # a failing callback must not kill the thread
            self._fire(f"watchdog: loop heartbeat stale {age / _NS:.2f}s")
        return True

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(self._period_s):
            with contextlib.suppress(Exception):
                self.check()


async def run_heartbeat(
    watchdog: Watchdog, clock: Clock, period_s: float = HEARTBEAT_PERIOD_S
) -> None:
    """The loop's pulse: run it as a supervised task for as long as the core lives."""
    while True:
        watchdog.beat()
        await clock.sleep(period_s)


# ---- the motion-aware port wrapper ----------


class WatchedPort:
    """A BodyPort that tells the watchdog when a motion command is in flight. Every method but the
    four motion commands passes straight through; `stop` is never delayed."""

    def __init__(
        self,
        inner: BodyPort,
        watchdog: Watchdog | None = None,
        *,
        now_ns: Callable[[], int] | None = None,
    ) -> None:
        self._inner = inner
        self._watchdog = watchdog
        self._active = 0
        self._now_ns = now_ns
        self.last_exit_ns: int | None = None  # when the last motion command ended (with now_ns)

    @property
    def motion_active(self) -> bool:
        return self._active > 0

    def _enter(self) -> None:
        self._active += 1
        if self._watchdog is not None:
            self._watchdog.set_motion(True)

    def _exit(self) -> None:
        self._active -= 1
        if self._now_ns is not None:
            # a motion shorter than a sampler's period is still seen through this stamp; a
            # failing clock never blocks the exit
            with contextlib.suppress(Exception):
                self.last_exit_ns = int(self._now_ns())
        if self._watchdog is not None:
            self._watchdog.set_motion(self._active > 0)

    async def drive(
        self, ly: float, rx: float, duration_s: float, *, origin: Origin, task_id: str
    ) -> BurstResult:
        self._enter()
        try:
            return await self._inner.drive(ly, rx, duration_s, origin=origin, task_id=task_id)
        finally:
            self._exit()

    async def stop(self, reason: str, *, origin: Origin = Origin.SYSTEM) -> bool:
        return await self._inner.stop(reason, origin=origin)

    async def dock(
        self, *, origin: Origin, task_id: str, grant: ReflexGrant | None = None
    ) -> ActionResult:
        self._enter()
        try:
            return await self._inner.dock(origin=origin, task_id=task_id, grant=grant)
        finally:
            self._exit()

    def bind_reflex_grant(self, grant: ReflexGrant) -> None:
        self._inner.bind_reflex_grant(grant)  # type: ignore[attr-defined]

    async def undock(self, *, origin: Origin, task_id: str) -> ActionResult:
        self._enter()
        try:
            return await self._inner.undock(origin=origin, task_id=task_id)
        finally:
            self._exit()

    async def look(self, *, origin: Origin, task_id: str) -> Snapshot:
        return await self._inner.look(origin=origin, task_id=task_id)

    async def turn_toward(self, degrees: float, *, origin: Origin, task_id: str) -> ActionResult:
        self._enter()
        try:
            return await self._inner.turn_toward(degrees, origin=origin, task_id=task_id)
        finally:
            self._exit()

    async def express(self, name: str) -> ActionResult:
        return await self._inner.express(name)

    def state(self) -> BodyState:
        return self._inner.state()


# ---- battery floor ----------


@dataclass(frozen=True)
class FloorAction:
    kind: str  # FLOOR_*
    pct: float
    halted: bool = False  # FLOOR_NEEDS_HUMAN only: stuck behind the halted latch, not a failed dock


class BatteryFloor:
    """The battery floor as a pure state machine: readings in, actions out.

    warn_pct: one FLOOR_WARN. At or below dock_pct (and not docked): FLOOR_DOCK. One dock attempt
    lasts from the dock's ACK until the dock state says docked or `dock_timeout_s` has passed (the
    bridge answers the ACK at once and the robot drives on for a minute or two): no second dock
    command goes out inside that window. A dock that errored or was refused waits `retry_after_s`.
    After `dock_retries` attempts that were really run (each one a full window) one
    FLOOR_NEEDS_HUMAN and no more dock. Below hard_pct: one FLOOR_CRITICAL on top. Charging
    resets everything; a refused dock (idle on the dock, no lease, link down) is not an attempt.
    A dock refused for the HALTED latch `dock_retries` times escalates once (FLOOR_NEEDS_HUMAN
    with `halted=True` on the action) instead of waiting for a resume that may never come; it
    re-arms when the latch is cleared. An unknown reading does nothing here: the governor already
    refuses non-dock motion."""

    def __init__(
        self,
        limits: gr.Limits,
        *,
        dock_retries: int,
        retry_after_s: float = DOCK_RETRY_AFTER_S,
        dock_timeout_s: float = DOCK_TIMEOUT_S,
        rearm_margin_pct: float = REARM_MARGIN_PCT,
    ) -> None:
        self._limits = limits
        self._retries = dock_retries
        self._retry_after_s = retry_after_s
        self._dock_timeout_s = dock_timeout_s
        self._margin = rearm_margin_pct
        self._reset()

    def _reset(self) -> None:
        self._warned = False
        self._critical = False
        self._attempts = 0
        self._needs_human = False
        self._in_flight = False
        self._returning = False
        self._next_dock_s = 0.0
        self._halted_refusals = 0
        self._halt_escalated = False
        self._last_pct = 0.0

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def needs_human(self) -> bool:
        return self._needs_human

    @property
    def returning(self) -> bool:
        """A battery-floor dock return is under way: FLOOR_DOCK went out and the robot has not
        been seen docked or charging since (a STOP does not clear it; the dock prompt reads it)."""
        return self._returning and not self._needs_human

    def update(
        self,
        pct: float | None,
        charging: bool | None,
        docked: bool | None,
        now_s: float,
        *,
        halted: bool = False,
    ) -> tuple[FloorAction, ...]:
        if charging is True:
            self._reset()
            return ()
        if not halted:
            self._halted_refusals = 0
            self._halt_escalated = False
        tier = gr.battery_tier(pct, self._limits)
        if tier is gr.BatteryTier.UNKNOWN or pct is None:
            return ()
        self._last_pct = pct
        if tier is gr.BatteryTier.OK:
            if pct > self._limits.warn_pct + self._margin:
                self._reset()
            return ()
        out: list[FloorAction] = []
        if not self._warned:
            self._warned = True
            out.append(FloorAction(FLOOR_WARN, pct))
        if tier is gr.BatteryTier.HARD and not self._critical:
            self._critical = True
            out.append(FloorAction(FLOOR_CRITICAL, pct))
        if docked is True:
            self._returning = False
            self._next_dock_s = 0.0  # it got there: a later knock off the dock starts fresh
            return tuple(out)
        if tier is gr.BatteryTier.WARN or self._needs_human or self._halt_escalated:
            return tuple(out)
        if self._in_flight or now_s < self._next_dock_s:
            return tuple(out)
        if self._attempts >= self._retries:
            self._needs_human = True
            out.append(FloorAction(FLOOR_NEEDS_HUMAN, pct))
            return tuple(out)
        self._in_flight = True
        self._returning = True
        out.append(FloorAction(FLOOR_DOCK, pct))
        return tuple(out)

    def dock_done(
        self, *, refused: bool, now_s: float, failed: bool = False, halted: bool = False
    ) -> tuple[FloorAction, ...]:
        """The dock request returned. A refusal is not an attempt; an ACK opens the attempt's
        window (`dock_timeout_s`); an error counts as an attempt but frees the retry timer."""
        self._in_flight = False
        if refused:
            self._next_dock_s = now_s + self._retry_after_s
            if halted:
                self._halted_refusals += 1
                if self._halted_refusals >= self._retries and not self._halt_escalated:
                    self._halt_escalated = True
                    return (FloorAction(FLOOR_NEEDS_HUMAN, self._last_pct, halted=True),)
            return ()
        self._halted_refusals = 0
        self._attempts += 1
        self._next_dock_s = now_s + (self._retry_after_s if failed else self._dock_timeout_s)
        return ()


class DockPolicy:
    """Where no dock is reachable the robot asks to be carried; if nobody answers in five minutes
    the escalation Announce goes out. `tick()` is clock-driven, no task."""

    def __init__(self, clock: Clock, publish: Publish, *, wait_s: float = CARRY_ME_WAIT_S) -> None:
        self._clock = clock
        self._publish = publish
        self._wait_ns = round(wait_s * _NS)
        self._asked_ns: int | None = None
        self._escalated = False

    @property
    def waiting(self) -> bool:
        return self._asked_ns is not None and not self._escalated

    def no_dock_here(self) -> None:
        if self._asked_ns is not None:
            return
        self._asked_ns = self._clock.monotonic_ns()
        self._escalated = False
        _announce(self._publish, self._clock, "carry_me", "carry_me")

    def acknowledged(self) -> None:
        """Somebody answered (picked it up, said so): stop waiting."""
        self._asked_ns = None
        self._escalated = False

    def tick(self) -> bool:
        """True when this call sent the escalation."""
        if self._asked_ns is None or self._escalated:
            return False
        if self._clock.monotonic_ns() - self._asked_ns < self._wait_ns:
            return False
        self._escalated = True
        _announce(self._publish, self._clock, "carry_me_unanswered", "carry_me_unanswered")
        return True


def _announce(
    publish: Publish, clock: Clock, kind: str, text_key: str, args: dict[str, str] | None = None
) -> None:
    ev = Announce(
        ts_ns=clock.monotonic_ns(),
        trace_id=new_trace_id(),
        kind=kind,
        text_key=text_key,
        args=args or {},
    )
    with contextlib.suppress(Exception):  # an Announce is notification; it can never block a stop
        publish(TOPIC_ANNOUNCE, ev)


# ---- the reflex runner ----------


class ReflexPort(BodyPort, Protocol):
    """A BodyPort that also takes the freshness inputs (BridgeBodyPort and the fake do)."""

    def note_telemetry(self) -> None: ...

    def note_battery(self) -> None: ...

    def bind_reflex_grant(self, grant: ReflexGrant) -> None: ...


class FireCounter(Protocol):
    @property
    def fire_count(self) -> int: ...


class Reflexes:
    """Feeds the port, runs the battery floor and the stale-telemetry stop.

    `on_telemetry` and `on_battery` are called from the loop, once per bridge TELEMETRY / BATTERY
    event; `run()` is the supervised task (call it inside the core's TaskGroup)."""

    def __init__(
        self,
        port: ReflexPort,
        cfg: BrainConfig,
        *,
        clock: Clock,
        publish: Publish,
        motion_active: Callable[[], bool],
        emergency: FireCounter | None = None,
        dock_policy: DockPolicy | None = None,
        stale_telemetry_s: float = gr.STALE_TELEMETRY_S,
        tick_s: float = TICK_S,
        dock_retry_after_s: float = DOCK_RETRY_AFTER_S,
    ) -> None:
        self._port = port
        self._clock = clock
        self._publish = publish
        self._motion_active = motion_active
        self._emergency = emergency
        self.dock_policy = dock_policy
        self._stale_s = stale_telemetry_s
        self._tick_s = tick_s
        self._seen_fires = emergency.fire_count if emergency is not None else 0
        self.floor = BatteryFloor(
            limits_from_config(cfg),
            dock_retries=cfg.battery.dock_retries,
            retry_after_s=dock_retry_after_s,
            dock_timeout_s=cfg.battery.dock_timeout_s,
        )
        self._dock_wanted = asyncio.Event()
        # the capability this runner's dock presents; made here, bound once, never handed out
        self._grant = ReflexGrant()
        port.bind_reflex_grant(self._grant)

    # ---- inputs ----------

    def on_telemetry(self) -> None:
        self._port.note_telemetry()

    def on_battery(self, doc: dict[str, Any] | None) -> tuple[FloorAction, ...]:
        """A BATTERY event: refresh the port's battery age first, then run the floor."""
        self._port.note_battery()
        pct, charging = parse_battery(doc)
        st = self._port.state()
        latched = st.halted or st.session == gr.SessionView.HALTED.value
        actions = self.floor.update(pct, charging, st.docked, self._now_s(), halted=latched)
        for a in actions:
            self._effect(a)
        return actions

    def _effect(self, a: FloorAction) -> None:
        args = {"pct": str(round(a.pct))}
        if a.kind == FLOOR_WARN:
            _announce(self._publish, self._clock, "battery_low", "battery_low", args)
        elif a.kind == FLOOR_CRITICAL:
            _announce(self._publish, self._clock, "battery_critical", "battery_critical", args)
        elif a.kind == FLOOR_DOCK:
            _announce(self._publish, self._clock, "battery_dock", "battery_dock", args)
            self._dock_wanted.set()
        # BatteryFloor makes only these four kinds (reflexes.py FloorAction calls): no 5th exit
        elif a.kind == FLOOR_NEEDS_HUMAN:  # pragma: no branch
            key = "halted_low_battery" if a.halted else "dock_failed"
            _announce(self._publish, self._clock, "needs_human", key, args)

    def _now_s(self) -> float:
        return self._clock.monotonic_ns() / _NS

    # ---- reflexes ----------

    async def check_telemetry(self) -> bool:
        """Stop when motion is active and no telemetry arrived for `stale_telemetry_s`.
        True when it stopped."""
        if not self._motion_active():
            return False
        age = self._port.state().telemetry_age_s
        if age is not None and age <= self._stale_s:
            return False
        await self._port.stop("stale_telemetry", origin=Origin.SYSTEM)
        return True

    async def sync_emergency(self) -> bool:
        """After any EmergencyStop burst (thread, socket, watchdog) trip the port's latch too."""
        if self._emergency is None:
            return False
        n = self._emergency.fire_count
        if n == self._seen_fires:
            return False
        self._seen_fires = n
        await self._port.stop("emergency_stop", origin=Origin.SYSTEM)
        return True

    async def tick(self) -> None:
        await self.sync_emergency()
        await self.check_telemetry()
        if self.dock_policy is not None:
            self.dock_policy.tick()

    async def do_dock(self) -> ActionResult | None:
        """One battery-floor dock request through the port (the governor can refuse it)."""
        refused, failed, halted = True, False, False
        res: ActionResult | None = None
        try:
            res = await self._port.dock(
                origin=Origin.SYSTEM, task_id=gr.REFLEX_TASK, grant=self._grant
            )
            refused = res.decision is not None and not res.decision.allowed
            halted = refused and res.decision is not None and gr.HALTED in res.decision.reasons
            failed = not refused and not res.ok  # stopped or errored: the robot is not docking
        except asyncio.CancelledError:
            refused, failed = False, True  # the request had gone out (STOP cancels it): an attempt
            raise
        except Exception:
            refused, failed = False, True  # the request ran and failed: it counts as an attempt
        finally:
            for a in self.floor.dock_done(
                refused=refused, now_s=self._now_s(), failed=failed, halted=halted
            ):
                self._effect(a)
        return res

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._tick_loop())
            tg.create_task(self._dock_loop())

    async def _tick_loop(self) -> None:
        while True:
            await self.tick()
            await self._clock.sleep(self._tick_s)

    async def _dock_loop(self) -> None:
        while True:
            await self._dock_wanted.wait()
            self._dock_wanted.clear()
            await self.do_dock()
