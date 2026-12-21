# Written for this repo (not from the private project).
"""A ready-to-move body over the simulated link: the wiring the tests and the demo share."""

from __future__ import annotations

from dataclasses import dataclass

from aibrain.body import governor_rules as gr
from aibrain.body.command_log import CommandLog
from aibrain.body.port import BridgeBodyPort
from aibrain.core.clock import ManualClock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState
from aibrain.sim.link import SimLink


@dataclass
class SimBody:
    clock: ManualClock
    link: SimLink
    log: CommandLog
    port: BridgeBodyPort
    cfg: BrainConfig


def make_sim_body(
    cfg: BrainConfig | None = None, *, ready: bool = True, start_ns: int = 1_000_000_000_000
) -> SimBody:
    """The real BridgeBodyPort over a SimLink, on a ManualClock, with an in-memory command log.

    The port itself starts fail-safe: halted, BUILD mode, unarmed, no telemetry. With `ready` the
    steps a running core takes are done here, in order: RUNTIME mode, an engaged session, one
    telemetry frame and one battery report noted, and the boot latch cleared by the owner.
    """
    cfg = cfg if cfg is not None else BrainConfig()
    clock = ManualClock(start_ns)
    link = SimLink(clock)
    log = CommandLog(None, clock)
    port = BridgeBodyPort(link, cfg, clock=clock, log=log)
    if ready:
        port.set_mode(gr.Mode.RUNTIME, armed=False)
        port.set_session(SessionState.ENGAGED, "sim")
        port.note_telemetry()
        port.note_battery()
        if not port.resume(Origin.OWNER_VERIFIED):
            raise RuntimeError("the owner could not clear the boot latch")
    return SimBody(clock=clock, link=link, log=log, port=port, cfg=cfg)
