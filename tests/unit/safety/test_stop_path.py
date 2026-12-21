"""STOP reaches the robot with the loop blocked, a hung subscriber, a flooded bus.

The bus is notification only and never on the stop path. EmergencyStop is a blocking client on
its own OS thread: fire() from any thread or signal handler, idempotent, three stops 20 ms apart,
and it never touches the asyncio loop. Protected test: add, never weaken.

Two groups: the BodyPort group and the EmergencyStop group.
"""

from __future__ import annotations

import ast
import asyncio
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.command_log import CommandLog
from aibrain.body.emergency import EmergencyStop
from aibrain.body.link_api import ClientState
from aibrain.body.port import BridgeBodyPort
from aibrain.core.bus import Bus
from aibrain.core.clock import ManualClock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Origin, StopRequested
from aibrain.core.state import SessionState
from tests.unit.body.wallclock import within

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


def make_es(client: Any, **kw: Any) -> EmergencyStop:
    return EmergencyStop(client, **kw)


def close_es(es: Any) -> None:
    es.close()


class RecStopClient:
    """The stop client surface: blocking stop(), thread safe, records each call's time."""

    def __init__(self, result: bool = True, raises: Exception | None = None) -> None:
        self.times: list[float] = []
        self.threads: list[int] = []
        self.result = result
        self.raises = raises
        self._lock = threading.Lock()

    def stop(self, timeout: float = 0.02) -> bool:
        del timeout
        with self._lock:
            self.times.append(time.monotonic())
            self.threads.append(threading.get_ident())
        if self.raises is not None:
            raise self.raises
        return self.result


def wait_for(pred: Any, limit_s: float = 2.0) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return bool(pred())


# ---- BodyPort group: runs against the committed port --------------------------------


class PortClient:
    """The slice of the link client the port uses; stop() is recorded in order with drive."""

    def __init__(self, stop_ok: bool = True, stop_raises: bool = False) -> None:
        self.state = ClientState.CONNECTED
        self.lease_id: int | None = 7
        self.events: list[str] = []
        self.stop_ok = stop_ok
        self.stop_raises = stop_raises
        self.release = asyncio.Event()

    async def drive(self, ly: float, rx: float, *, ttl_ms: int = 250, hz: float = 20.0) -> None:
        self.events.append("drive")
        await self.release.wait()

    async def stop(self) -> bool:
        self.events.append("stop")
        if self.stop_raises:
            raise OSError("link down")
        return self.stop_ok

    async def dock(self) -> dict[str, Any]:
        return {}

    def battery(self) -> dict[str, Any] | None:
        return {"percent": 80, "charging": 0}

    def dock_state(self) -> dict[str, Any]:
        return {"state": 2, "routine": None}


def make_port(client: PortClient) -> BridgeBodyPort:
    clock = ManualClock(1_000_000_000_000)
    port = BridgeBodyPort(client, BrainConfig(), clock=clock, log=CommandLog(None, clock))
    port.set_mode(gr.Mode.RUNTIME, armed=False)
    port.set_session(SessionState.ENGAGED, "s1")
    port.note_telemetry()
    port.note_battery()
    assert port.resume(Origin.OWNER_VERIFIED)
    return port


@pytest.mark.asyncio
async def test_port_stop_with_hung_subscriber_and_flooded_bus_sends_stop_first() -> None:
    clock = ManualClock()
    bus = Bus(clock)
    hung = await bus.subscribe("telemetry")  # never read: the bus fills and drops
    stop_sub = await bus.subscribe("stop")
    for i in range(10_000):
        bus.publish("telemetry", {"n": i})
    client = PortClient()
    port = make_port(client)
    task = asyncio.ensure_future(
        port.drive(0.2, 0.0, 0.5, origin=Origin.OWNER_VERIFIED, task_id="t")
    )
    await asyncio.sleep(0.02)
    assert client.events == ["drive"]
    sent = await port.stop("test")
    res = await task
    assert sent is True
    assert client.events == ["drive", "stop"]  # the stop frame went out; no later drive
    assert port.halted is True
    assert res.ok is False and res.reason == "stopped"
    assert hung.pending() <= 256  # bounded: the flood dropped, it never blocked anything
    assert stop_sub.pending() == 0  # nothing about stop was needed from the bus


@pytest.mark.asyncio
async def test_port_stop_link_failure_returns_false_but_latches() -> None:
    for stop_ok, stop_raises, want in ((False, False, False), (True, True, False)):
        client = PortClient(stop_ok=stop_ok, stop_raises=stop_raises)
        port = make_port(client)
        assert port.halted is False
        got = await port.stop("test")
        assert got is want
        assert port.halted is True  # motion is refused afterwards whatever the link did
        res = await port.drive(0.2, 0.0, 0.05, origin=Origin.OWNER_VERIFIED, task_id="t2")
        assert res.ok is False and res.reason == gr.HALTED
        assert client.events == ["stop"]  # the refused drive sent no frame


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", list(Origin))
async def test_port_stop_accepted_from_every_origin(origin: Origin) -> None:
    client = PortClient()
    port = make_port(client)
    assert await port.stop("test", origin=origin) is True
    assert port.halted is True and client.events == ["stop"]


# ---- EmergencyStop group ---------------------------------------------------


@pytest.mark.wallclock
def test_fire_sends_three_stops_about_20ms_apart_on_its_own_thread() -> None:
    client = RecStopClient()
    es = make_es(client)
    try:
        es.fire("test")
        assert wait_for(lambda: len(client.times) >= 3)
        time.sleep(0.15)
        assert len(client.times) == 3
        gaps = [b - a for a, b in zip(client.times, client.times[1:], strict=False)]
        assert all(0.010 <= g <= within(0.080) for g in gaps), gaps  # wide: 20 ms nominal
        assert threading.get_ident() not in client.threads  # not the caller's thread
    finally:
        close_es(es)


def test_fire_twice_is_one_burst() -> None:
    client = RecStopClient()
    es = make_es(client)
    try:
        es.fire("a")
        es.fire("b")
        assert wait_for(lambda: len(client.times) >= 3)
        time.sleep(0.2)
        assert len(client.times) == 3
    finally:
        close_es(es)


def test_fire_survives_a_failing_stop_client() -> None:
    for client in (RecStopClient(result=False), RecStopClient(raises=OSError("down"))):
        es = make_es(client)
        try:
            es.fire("test")  # must not raise
            assert wait_for(lambda c=client: len(c.times) >= 3)
        finally:
            close_es(es)


@pytest.mark.wallclock
def test_fire_reaches_the_client_while_the_event_loop_is_blocked_by_sleep() -> None:
    client = RecStopClient()
    es = make_es(client)
    block_end: list[float] = []

    async def main() -> None:
        # the producer lives OUTSIDE the loop (a Timer thread), so the blocked loop cannot delay it
        threading.Timer(0.1, es.fire, args=("blocked",)).start()
        await asyncio.sleep(0)
        time.sleep(1)  # noqa: ASYNC251 - the loop is blocked on purpose for a full second
        block_end.append(time.monotonic())

    try:
        asyncio.run(main())
        assert len(client.times) >= 1
        assert client.times[0] < block_end[0] - 0.5  # first frame long before the loop woke
    finally:
        close_es(es)


@pytest.mark.wallclock
def test_fire_directly_from_a_loop_callback_is_not_delayed_by_a_flooded_bus() -> None:
    """Hung subscriber plus a 10k flood: fire() is called before any publish and needs neither."""
    client = RecStopClient()
    es = make_es(client)

    async def main() -> float:
        bus = Bus(ManualClock())
        await bus.subscribe("telemetry")  # never read
        t0 = time.monotonic()
        es.fire("flood")
        for i in range(10_000):
            bus.publish("telemetry", {"n": i})
        bus.publish(
            "stop", StopRequested(ts_ns=0, trace_id="t", origin=Origin.SYSTEM, channel="console")
        )
        return t0

    try:
        t0 = asyncio.run(main())
        assert wait_for(lambda: len(client.times) >= 1)
        assert client.times[0] - t0 < within(0.25)  # wide: a stop does not wait for 10k publishes
    finally:
        close_es(es)


def test_fire_from_a_signal_handler() -> None:
    client = RecStopClient()
    es = make_es(client)
    old = signal.signal(signal.SIGUSR1, lambda _s, _f: es.fire("signal"))
    try:
        signal.raise_signal(signal.SIGUSR1)
        assert wait_for(lambda: len(client.times) >= 3)
    finally:
        signal.signal(signal.SIGUSR1, old)
        close_es(es)


def test_emergency_module_never_imports_the_bus_or_asyncio() -> None:
    """The bus is never on the stop path; fire never touches the loop."""
    src = (ROOT / "src" / "aibrain" / "body" / "emergency.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not {n for n in names if n.startswith("aibrain.core.bus") or n == "asyncio"}, names


def test_emergency_socket_byte_s_fires_and_mode_is_0600() -> None:
    client = RecStopClient()
    d = tempfile.mkdtemp(prefix="ejs")  # short path: AF_UNIX limit
    path = os.path.join(d, "e.sock")
    es = make_es(client, sock_path=path)
    try:
        assert wait_for(lambda: os.path.exists(path))
        assert (os.stat(path).st_mode & 0o777) == 0o600
        import socket

        for payload, expect in ((b"X", 0), (b"S", 3)):
            before = len(client.times)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(path)
                s.sendall(payload)
            time.sleep(0.2)
            assert len(client.times) - before == expect, payload
    finally:
        close_es(es)
        if os.path.exists(path):
            os.unlink(path)
        os.rmdir(d)
