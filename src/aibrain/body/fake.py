"""FakeBodyPort: a BodyPort for tests of the code above the body.

It runs the REAL governor rules (`governor_rules.decide`) over a settable body view, so a refusal
carries the same reason codes as the bridge-backed port, and it models the part of STOP the rest of
the core relies on: STOP is never refused, sets the halted latch, ends a held burst and is the only
thing that does. It needs no bridge, no clock and no CommandLog; every call is recorded in `calls`.

Defaults describe a robot that is ready to move: ENGAGED, RUNTIME mode, link up, lease held, fresh
telemetry, battery 80 %, not charging, off the dock, calibrated. Change the public attributes to
reach any other state. A motion returns at once unless `hold` is True; then it waits for `release()`
or for STOP, like a burst that runs until its deadline.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from aibrain.body import governor_rules as gr
from aibrain.body.port import (
    STOPPED,
    VOICE_MOTION_OFF,
    ActionResult,
    BodyRefused,
    BodyState,
    BurstResult,
    ReflexGrant,
    Snapshot,
    in_voice_turn,
    parse_battery,
    voice_motion_blocked,
)
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

DEFAULT_LIMITS = gr.Limits(axis_cap=1.0, max_burst_s=1.5, warn_pct=30, dock_pct=25, hard_pct=10)


@dataclass
class Call:
    """One recorded call: the method, its arguments and (for motion) the governor decision."""

    name: str
    args: tuple[Any, ...] = ()
    decision: gr.Decision | None = None
    origin: Origin | None = None


@dataclass
class FakeBodyPort:
    limits: gr.Limits = DEFAULT_LIMITS
    session: SessionState = SessionState.ENGAGED
    mode: gr.Mode = gr.Mode.RUNTIME
    armed: bool = False
    config_valid: bool = True
    link_up: bool = True
    lease_held: bool = True
    preempted: bool = False
    calibrated: bool = True
    battery_pct: float | None = 80.0
    charging: bool | None = False
    docked: bool | None = False
    telemetry_age_s: float | None = 0.0
    vetoes: dict[str, bool] = field(default_factory=lambda: {})
    stop_result: bool = True  # what stop() returns (False: the link did not take it)
    snapshot: Snapshot = field(default_factory=lambda: Snapshot(jpeg=b"", ts_ns=0))
    hold: bool = False  # True: a motion waits for release() or STOP
    calls: list[Call] = field(default_factory=lambda: [])
    telemetry_notes: int = 0
    battery_notes: int = 0
    _latch: gr.HaltLatch = field(
        init=False, repr=False, default_factory=lambda: gr.HaltLatch(False)
    )
    _running: asyncio.Event | None = field(init=False, repr=False, default=None)
    _reflex_grant: ReflexGrant | None = field(init=False, repr=False, default=None)
    _ended_by_stop: bool = field(init=False, repr=False, default=False)

    # ---- BodyPort ----------

    @property
    def halted(self) -> bool:
        return self._latch.halted

    @property
    def motion_active(self) -> bool:
        return self._running is not None

    def state(self) -> BodyState:
        v = self._view()
        return BodyState(
            battery_pct=v.battery_pct,
            charging=v.charging,
            docked=v.docked,
            link_up=v.link_up,
            lease_held=v.lease_held,
            halted=v.halted,
            session=v.session.value,
            telemetry_age_s=v.telemetry_age_s,
            no_motion_reasons=gr.state_reasons(v, self.limits, gr.CommandKind.DRIVE),
            vetoes=v.vetoes,
            latch=self._latch.snapshot(),
        )

    async def drive(
        self, ly: float, rx: float, duration_s: float, *, origin: Origin, task_id: str
    ) -> BurstResult:
        req = gr.MotionRequest(gr.CommandKind.DRIVE, origin, ly=ly, rx=rx, duration_s=duration_s)
        dec = self._decide(req, "drive", (ly, rx, duration_s, task_id))
        if not dec.allowed:
            return BurstResult(ok=False, decision=dec, reason=dec.reason)
        stopped = await self._move()
        return BurstResult(ok=not stopped, decision=dec, reason=STOPPED if stopped else "")

    async def stop(self, reason: str, *, origin: Origin = Origin.SYSTEM) -> bool:
        self._latch.trip(reason or "stop", origin)
        self.calls.append(Call("stop", (reason,), origin=origin))
        if self._running is not None:
            self._ended_by_stop = True
            self._running.set()
        return self.stop_result

    async def dock(
        self, *, origin: Origin, task_id: str, grant: ReflexGrant | None = None
    ) -> ActionResult:
        # parity with BridgeBodyPort.dock: only the bound grant marks the reflex
        reflex = grant is not None and grant is self._reflex_grant
        req = gr.MotionRequest(gr.CommandKind.DOCK, origin, reflex=reflex)
        return await self._motion(req, "dock", task_id)

    def bind_reflex_grant(self, grant: ReflexGrant) -> None:
        if not isinstance(grant, ReflexGrant):
            raise ValueError("a reflex grant must be a ReflexGrant")
        if self._reflex_grant is not None and self._reflex_grant is not grant:
            raise ValueError("a reflex grant is already bound to this port")
        self._reflex_grant = grant

    async def undock(self, *, origin: Origin, task_id: str) -> ActionResult:
        return await self._motion(
            gr.MotionRequest(gr.CommandKind.UNDOCK, origin), "undock", task_id
        )

    async def turn_toward(self, degrees: float, *, origin: Origin, task_id: str) -> ActionResult:
        req = gr.MotionRequest(gr.CommandKind.TURN, origin, degrees=degrees)
        return await self._motion(req, "turn", task_id, (degrees,))

    async def look(self, *, origin: Origin, task_id: str) -> Snapshot:
        dec = self._decide(gr.MotionRequest(gr.CommandKind.LOOK, origin), "look", (task_id,))
        if not dec.allowed:
            raise BodyRefused(dec.reason, dec)
        return self.snapshot

    async def express(self, name: str) -> ActionResult:
        self.calls.append(Call("express", (name,)))
        return ActionResult(ok=False, decision=None, reason="express_unavailable")

    # ---- the inputs a reflex or the core feeds the real port ----------

    def note_telemetry(self) -> None:
        self.telemetry_notes += 1
        self.telemetry_age_s = 0.0

    def note_battery(self) -> None:
        self.battery_notes += 1

    def resume(self, origin: Origin, *, console: bool = False) -> bool:
        ok = False if in_voice_turn() else self._latch.clear(origin, console=console)
        self.calls.append(Call("resume", (console,), origin=origin))
        return ok

    def note_info(self, doc: dict[str, Any]) -> None:
        """Take the battery from a BATTERY-event or INFO battery dict."""
        pct, charging = parse_battery(doc)
        self.battery_pct, self.charging = pct, charging

    # ---- internals ----------

    def names(self) -> list[str]:
        return [c.name for c in self.calls]

    def _view(self) -> gr.BodyView:
        active: list[str] = []
        for name, on in self.vetoes.items():
            if on:
                active.append(name)
        return gr.BodyView(
            halted=self._latch.halted,
            session=gr.SessionView(self.session.value),
            mode=self.mode,
            armed=self.armed,
            config_valid=self.config_valid,
            link_up=self.link_up,
            telemetry_age_s=self.telemetry_age_s,
            lease_held=self.lease_held,
            preempted=self.preempted,
            calibrated=self.calibrated,
            battery_pct=self.battery_pct,
            charging=self.charging,
            docked=self.docked,
            vetoes=tuple(active),
        )

    def _decide(self, req: gr.MotionRequest, name: str, args: tuple[Any, ...]) -> gr.Decision:
        dec = gr.decide(req, self._view(), self.limits)
        if (  # parity with BridgeBodyPort._gate: the voice channel never moves
            dec.allowed and req.kind in gr.MOTION_KINDS and voice_motion_blocked()
        ):
            dec = gr.Decision(
                allowed=False,
                reason=VOICE_MOTION_OFF,
                reasons=(VOICE_MOTION_OFF,),
                kind=req.kind,
                ly=0.0,
                rx=0.0,
                duration_s=0.0,
                degrees=0.0,
                notes=(),
            )
        if dec.allowed and req.kind in gr.MOTION_KINDS and self._running is not None:
            dec = gr.Decision(
                allowed=False,
                reason="burst_active",
                reasons=("burst_active",),
                kind=req.kind,
                ly=0.0,
                rx=0.0,
                duration_s=0.0,
                degrees=0.0,
                notes=(),
            )
        self.calls.append(Call(name, args, decision=dec, origin=req.origin))
        return dec

    async def _motion(
        self, req: gr.MotionRequest, name: str, task_id: str, extra: tuple[Any, ...] = ()
    ) -> ActionResult:
        dec = self._decide(req, name, (*extra, task_id))
        if not dec.allowed:
            return ActionResult(ok=False, decision=dec, reason=dec.reason)
        stopped = await self._move()
        return ActionResult(ok=not stopped, decision=dec, reason=STOPPED if stopped else "")

    def release(self) -> None:
        """End a held motion normally (as if its burst ran its length)."""
        if self._running is not None:
            self._running.set()

    async def _move(self) -> bool:
        """Run one motion; True when STOP ended it. Without `hold` it completes at once."""
        if not self.hold:
            return False
        ev = asyncio.Event()
        self._running = ev
        self._ended_by_stop = False
        try:
            await ev.wait()
        finally:
            self._running = None
        return self._ended_by_stop
