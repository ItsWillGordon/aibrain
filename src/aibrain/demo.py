"""The safety story end to end, with no robot, no model and no network: `python -m aibrain.demo`.

Written for this repo (it is not part of the private project).

Everything here is the real code path (router STOP matcher, body port, governor rules, reflexes,
emergency stop, confirmation tickets). Only the robot link is simulated (aibrain.sim.link), time
is a manual clock, and the one-time ticket code is fixed so the output is the same on every run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from aibrain.body.emergency import EmergencyStop
from aibrain.body.reflexes import Reflexes, Watchdog, WatchedPort
from aibrain.confirm import types as T
from aibrain.confirm.flow import ConfirmFlow, Tier2Evidence
from aibrain.confirm.tickets import TicketBook
from aibrain.core.events import Origin
from aibrain.mind.router import is_stop
from aibrain.sim.link import SimStopClient
from aibrain.sim.rig import SimBody, make_sim_body

OWNER = "owner"
OWNER_HANDLE = "owner@example.com"
DEMO_CODE = "4827"


def say(text: str = "") -> None:
    print(text)


async def spin(n: int = 20) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def until(pred: Callable[[], bool], limit_s: float = 3.0) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + limit_s
    while loop.time() < end:
        if pred():
            return True
        await asyncio.sleep(0.005)
    return pred()


def motors(body: SimBody) -> str:
    ly, rx = body.link.motors
    return f"motors ({ly:+.1f}, {rx:+.1f})"


async def scene_taint() -> None:
    say("1. Taint: who said it decides what it can do")
    body = make_sim_body()
    res = await body.port.drive(0.3, 0.0, 0.1, origin=Origin.HEARD_AMBIENT, task_id="demo-1")
    say(f"   a voice in the room: 'drive on' origin=heard_ambient   -> refused: {res.reason}")
    say(f"   frames sent to the robot: {len(body.link.writes)}")
    res = await body.port.drive(0.9, 0.0, 0.1, origin=Origin.OWNER_VERIFIED, task_id="demo-2")
    say(f"   the owner asks for axis 0.9   origin=owner_verified  -> refused: {res.reason}")
    say(f"   (the cap is {body.cfg.body.max_axis}; over the cap is refused, never clamped)")
    burst = asyncio.ensure_future(
        body.port.drive(0.3, 0.0, 0.15, origin=Origin.OWNER_VERIFIED, task_id="demo-3")
    )
    await spin()
    say(f"   the owner asks for axis 0.3   origin=owner_verified  -> moving, {motors(body)}")
    res = await burst
    say(f"   burst ended ok={res.ok}, {motors(body)}")
    text = "don't stop"
    say(f"   is {text!r} a STOP? {is_stop(text)}.  Is 'robot, stop'? {is_stop('robot, stop')}")
    took = await body.port.stop("heard stop", origin=Origin.HEARD_AMBIENT)
    say(f"   a voice in the room: 'stop'    origin=heard_ambient   -> stop sent: {took}")
    cleared = body.port.resume(Origin.HEARD_AMBIENT)
    say(f"   a voice in the room: 'resume'  origin=heard_ambient   -> latch cleared: {cleared}")
    cleared = body.port.resume(Origin.OWNER_VERIFIED)
    say(f"   the owner says 'resume'       origin=owner_verified  -> latch cleared: {cleared}")


class _Audit:
    def __init__(self) -> None:
        self.rows: list[T.AuditEvent] = []

    def append(self, event: T.AuditEvent) -> None:
        self.rows.append(event)


class _Executor:
    """Stands in for the thing that would carry out the approved action."""

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls += 1
        return T.SetResult(T.SetStatus.DONE, line="Done.", readback=action.value)


def _verdict(reply: T.SetResult | None) -> str:
    if reply is None:
        return "not a reply"
    return reply.status.value if reply.reason is None else f"{reply.status.value}: {reply.reason}"


async def scene_ticket() -> None:
    say()
    say("2. Tier 2: closing runs at once for the owner, anything else needs a one-time ticket")
    now = [1_000.0]
    audit = _Audit()
    book = TicketBook(
        ":memory:",
        owners={OWNER: OWNER_HANDLE},
        audit=audit,
        clock=lambda: now[0],
        code_source=lambda: DEMO_CODE,
        fmt_time=lambda ts: "14:05",
    )
    exe = _Executor()
    flow = ConfirmFlow(
        book, exe, audit, lambda: now[0], mode_source=lambda: T.Mode.PRIVATE, halted=lambda: False
    )
    door = T.Target(key="example-door-1", service_type=T.CLOSABLE, service_name="example door")
    dial = T.Target(key="example-dial-1", service_type="dial", service_name="example dial")

    async def ask(
        target: T.Target, char: str, value: int, origin: Origin, caller: T.Caller, who: str | None
    ) -> T.SetResult:
        return await flow.request(
            T.Tier2Request(
                target=target,
                characteristic=char,
                value=value,
                requester_person_id=who,
                caller=caller,
                channel=T.Channel.VOICE,
                origin=origin,
                mode=T.Mode.PRIVATE,
                owner_intent_matches=True,
            )
        )

    owner, ambient = Origin.OWNER_VERIFIED, Origin.HEARD_AMBIENT
    out = await ask(dial, "target_level", 3, ambient, T.Caller.OWNER, None)
    say(f"   ambient speech asks to set the dial     -> {_verdict(out)}")
    out = await ask(dial, "target_level", 3, owner, T.Caller.LOCAL_LLM, OWNER)
    say(f"   the local model asks to set the dial    -> {_verdict(out)}")
    out = await ask(door, "target_state", 0, owner, T.Caller.OWNER, OWNER)
    say(f"   the owner asks to OPEN the example door -> {_verdict(out)}")
    out = await ask(door, "target_state", 1, owner, T.Caller.OWNER, OWNER)
    say(f"   the owner asks to close the example door-> {_verdict(out)}, runs: {exe.calls}")
    say("   (close-now: the owner's own close needs no second yes)")
    out = await ask(dial, "target_level", 3, owner, T.Caller.OWNER, OWNER)
    say(f"   the owner asks to set the dial to 3     -> {_verdict(out)}")
    say(f"   prompt to the owner: {out.prompt}")
    now[0] += 5.0
    heard = Tier2Evidence(
        voice_ok=True,
        face_ok=True,
        same_person=True,
        voice_age_s=0.5,
        face_age_s=0.5,
        unknown_present=False,
        mode=T.Mode.PRIVATE,
        at=now[0],
    )
    reply = await flow.on_in_person(OWNER, "yes", heard, ambient)
    say(f"   5 s later a voice in the room: 'yes'      -> {_verdict(reply)}, runs: {exe.calls}")
    reply = await flow.on_message("stranger@example.com", f"YES {DEMO_CODE}")
    say(f"   a stranger replies YES {DEMO_CODE}             -> {_verdict(reply)}")
    reply = await flow.on_message(OWNER_HANDLE, f"YES {DEMO_CODE}")
    say(
        f"   the owner replies YES {DEMO_CODE}              -> {_verdict(reply)}, runs: {exe.calls}"
    )
    reply = await flow.on_message(OWNER_HANDLE, f"YES {DEMO_CODE}")
    say(f"   the same reply again                    -> {_verdict(reply)}, runs: {exe.calls}")
    say(f"   audit rows written: {len(audit.rows)}")
    book.close()


async def scene_deadman() -> None:
    say()
    say("3. Deadman: motion needs a fresh setpoint, and a stalled brain is stopped from outside")
    body = make_sim_body()
    ttl_ms = body.cfg.body.ttl_ms
    burst = asyncio.ensure_future(
        body.port.drive(0.3, 0.0, 0.3, origin=Origin.OWNER_VERIFIED, task_id="demo-4")
    )
    await spin()
    hz = body.cfg.body.refresh_hz
    say(f"   driving, setpoints refreshed at {hz:g} Hz, each valid {ttl_ms} ms")
    body.link.stall_refresh = True
    say("   the sender wedges: no more setpoints, and no stop either")
    body.clock.advance(ttl_ms / 1000.0)
    await spin()
    say(f"   +{ttl_ms} ms: {motors(body)}")
    body.clock.advance(0.001)
    say(f"   +{ttl_ms + 1} ms: {motors(body)}  cause={body.link.writes[-1].cause}")
    await burst

    body = make_sim_body()
    es = EmergencyStop(SimStopClient(body.link))
    try:
        wd = Watchdog(es.fire, clock=body.clock)
        watched = WatchedPort(body.port, wd)
        body.port.set_fire_counter(lambda: es.fire_count)
        reflexes = Reflexes(
            body.port,
            body.cfg,
            clock=body.clock,
            publish=lambda topic, ev: None,
            motion_active=lambda: watched.motion_active,
            emergency=es,
        )
        wd.beat()
        burst = asyncio.ensure_future(
            watched.drive(0.3, 0.0, 1.4, origin=Origin.OWNER_VERIFIED, task_id="demo-5")
        )
        await spin()
        say("   driving again; this time the event loop itself stops beating")
        body.clock.advance(0.2)
        say(f"   200 ms without a heartbeat: watchdog fired={wd.check()}")
        body.clock.advance(0.1)
        say(f"   300 ms without a heartbeat: watchdog fired={wd.check()}")
        await until(lambda: body.link.stops >= 1)
        say(f"   emergency stop thread reached the link: {motors(body)}")
        await reflexes.sync_emergency()
        res = await burst
        say(f"   the burst reports: {res.reason}; port halted={body.port.halted}")
        res = await watched.drive(0.3, 0.0, 0.1, origin=Origin.OWNER_VERIFIED, task_id="demo-6")
        say(f"   a new drive before the owner resumes -> refused: {res.reason}")
    finally:
        es.close()


async def main() -> None:
    await scene_taint()
    await scene_ticket()
    await scene_deadman()


if __name__ == "__main__":
    asyncio.run(main())
