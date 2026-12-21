"""EmergencyStop: the stop path that needs nothing but a socket write.

Covers the burst (three frames 20 ms apart, own thread), idempotence, a failing client, reopen of
the pre-opened connection, the on_fired hook, close and the 0600 socket. The pair file
(tests/unit/safety/test_stop_path.py) holds the hard conditions: blocked loop, flooded bus,
signal handler.
"""

from __future__ import annotations

import ast
import os
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from aibrain.body.emergency import EmergencyStop
from tests.unit.body.wallclock import within

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


class RecClient:
    """The stop client surface: stop(timeout) -> bool, plus optional open/close/is_open."""

    def __init__(self, *, ok: bool = True, raises: bool = False) -> None:
        self.ok = ok
        self.raises = raises
        self.times: list[float] = []
        self.threads: list[int] = []
        self.opens = 0
        self.closed = False
        self._lock = threading.Lock()

    def stop(self, timeout: float = 0.02) -> bool:
        del timeout
        with self._lock:
            self.times.append(time.monotonic())
            self.threads.append(threading.get_ident())
        if self.raises:
            raise OSError("link down")
        return self.ok

    def close(self) -> None:
        self.closed = True


class ReopenClient(RecClient):
    """Stops fail until open() ran; open() can be made to fail."""

    def __init__(self, *, open_fails: bool = False, start_open: bool = False) -> None:
        super().__init__(ok=False)
        self.is_open = start_open
        self.open_fails = open_fails

    def open(self) -> None:
        self.opens += 1
        if self.open_fails:
            raise OSError("refused")
        self.is_open = True
        self.ok = True


def wait_for(pred: Any, limit_s: float = 3.0) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.003)
    return bool(pred())


@pytest.fixture
def made() -> Any:
    items: list[EmergencyStop] = []

    def make(client: Any, **kw: Any) -> EmergencyStop:
        es = EmergencyStop(client, **kw)
        items.append(es)
        return es

    yield make
    for es in items:
        es.close()


# ---- the burst ----------


@pytest.mark.wallclock
def test_one_fire_is_three_frames_on_the_worker_thread(made: Any) -> None:
    c = RecClient()
    es = made(c)
    es.fire("test")
    assert wait_for(lambda: len(c.times) >= 3)
    time.sleep(0.15)
    assert len(c.times) == 3
    gaps = [b - a for a, b in zip(c.times, c.times[1:], strict=False)]
    assert all(0.010 <= g <= within(0.090) for g in gaps), gaps
    assert threading.get_ident() not in c.threads
    assert es.fire_count == 1 and es.last_ok is True


def test_frame_count_and_gap_are_parameters(made: Any) -> None:
    c = RecClient()
    es = made(c, count=5, gap_s=0.0)
    es.fire("x")
    assert wait_for(lambda: len(c.times) >= 5)
    time.sleep(0.1)
    assert len(c.times) == 5


def test_fires_inside_one_burst_join_it_and_a_later_fire_is_a_new_burst(made: Any) -> None:
    c = RecClient()
    es = made(c, gap_s=0.05)
    es.fire("a")
    es.fire("b")
    es.fire("c")
    assert wait_for(lambda: len(c.times) >= 3)
    time.sleep(0.25)
    assert len(c.times) == 3 and es.fire_count == 1
    es.fire("d")
    assert wait_for(lambda: len(c.times) >= 6)
    time.sleep(0.2)
    assert len(c.times) == 6 and es.fire_count == 2


def test_a_fire_after_the_last_frame_started_is_not_swallowed(made: Any) -> None:
    """The flag is cleared only before the final frame: a fire that lands after that point makes a
    second burst. Fired from inside the last frame to land exactly there."""
    c = RecClient()
    es_box: list[EmergencyStop] = []
    fired_again: list[bool] = []

    real_stop = c.stop

    def stop(timeout: float = 0.02) -> bool:
        out = real_stop(timeout)
        if len(c.times) == 3 and not fired_again:
            fired_again.append(True)
            es_box[0].fire("late")
        return out

    c.stop = stop  # type: ignore[method-assign]
    es = made(c, gap_s=0.0)
    es_box.append(es)
    es.fire("first")
    assert wait_for(lambda: len(c.times) >= 6)
    time.sleep(0.1)
    assert len(c.times) == 6 and es.fire_count == 2


def test_fire_survives_a_failing_client(made: Any) -> None:
    for c in (RecClient(ok=False), RecClient(raises=True)):
        es = made(c)
        es.fire("test")  # must not raise
        assert wait_for(lambda c=c: len(c.times) >= 3)
        assert wait_for(lambda es=es: es.last_ok is False)


# ---- the pre-opened connection ----------


def test_idle_worker_opens_a_closed_client(made: Any) -> None:
    c = ReopenClient()
    made(c)
    assert wait_for(lambda: c.opens >= 1 and c.is_open)


def test_an_open_client_is_not_reopened_at_start(made: Any) -> None:
    c = ReopenClient(start_open=True)
    c.ok = True  # an open connection that works: nothing to reopen
    es = made(c)
    es.fire("x")
    assert wait_for(lambda: es.last_ok is True)
    time.sleep(0.1)
    assert c.opens == 0


def test_all_frames_failed_then_one_reopen_and_one_more_stop(made: Any) -> None:
    c = ReopenClient(start_open=True)
    c.ok = False  # open and silent: the three frames fail
    es = made(c)
    es.fire("x")
    assert wait_for(lambda: c.opens == 1 and len(c.times) >= 4)
    assert wait_for(lambda: es.last_ok is True)
    assert len(c.times) == 4


def test_reopen_failure_is_survived_and_no_extra_frame_is_sent(made: Any) -> None:
    c = ReopenClient(open_fails=True, start_open=True)
    c.ok = False
    es = made(c)
    es.fire("x")
    assert wait_for(lambda: es.last_ok is False)
    assert len(c.times) == 3


# ---- on_fired, close ----------


def test_on_fired_gets_the_latest_reason_and_its_errors_are_swallowed(made: Any) -> None:
    reasons: list[str] = []

    def hook(reason: str) -> None:
        reasons.append(reason)
        raise RuntimeError("subscriber bug")

    c = RecClient()
    es = made(c, on_fired=hook, gap_s=0.03)
    es.fire("first")
    es.fire("second")
    assert wait_for(lambda: reasons == ["second"])
    es.fire("again")  # the worker survived the raising hook
    assert wait_for(lambda: reasons == ["second", "again"])


def test_close_is_idempotent_stops_the_threads_and_ignores_later_fires() -> None:
    c = RecClient()
    es = EmergencyStop(c)
    es.close()
    es.close()
    es.fire("late")  # no raise
    time.sleep(0.1)
    assert c.times == [] and c.closed is True
    assert not any(t.name.startswith("emergency") for t in threading.enumerate())


@pytest.mark.wallclock
def test_close_during_a_burst_returns_promptly() -> None:
    c = RecClient()
    es = EmergencyStop(c, count=50, gap_s=0.5)
    es.fire("x")
    assert wait_for(lambda: len(c.times) >= 1)
    t0 = time.monotonic()
    es.close()
    assert time.monotonic() - t0 < within(1.5)


@pytest.mark.parametrize(
    "kw", [{"count": 0}, {"gap_s": -0.1}, {"timeout_s": 0.0}, {"timeout_s": -1.0}]
)
def test_bad_parameters_are_refused(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EmergencyStop(RecClient(), **kw)  # type: ignore[arg-type]


# ---- run/emergency.sock ----------


def _send(path: str, payload: bytes) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        s.connect(path)
        s.sendall(payload)


@pytest.fixture
def sockdir() -> Any:
    d = tempfile.mkdtemp(prefix="ems")  # short path: the AF_UNIX limit is 104 bytes
    yield d
    for name in os.listdir(d):
        os.unlink(os.path.join(d, name))
    os.rmdir(d)


def test_socket_is_0600_and_only_the_byte_s_fires(made: Any, sockdir: str) -> None:
    path = os.path.join(sockdir, "e.sock")
    c = RecClient()
    made(c, sock_path=path)
    assert wait_for(lambda: os.path.exists(path))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    for payload in (b"X", b"s", b"\x00", b"x"):
        _send(path, payload)
    time.sleep(0.2)
    assert c.times == []
    _send(path, b"S")
    assert wait_for(lambda: len(c.times) >= 3)


def test_socket_connect_and_hang_up_without_a_byte_does_nothing(made: Any, sockdir: str) -> None:
    path = os.path.join(sockdir, "e.sock")
    c = RecClient()
    made(c, sock_path=path)
    assert wait_for(lambda: os.path.exists(path))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(path)
    time.sleep(0.2)
    assert c.times == []
    _send(path, b"S")  # still serving
    assert wait_for(lambda: len(c.times) >= 3)


def test_a_leftover_socket_file_is_replaced_but_a_regular_file_is_not(
    made: Any, sockdir: str
) -> None:
    path = os.path.join(sockdir, "e.sock")
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(path)
    dead.close()  # the file stays, nothing listens: a dead process's leftover
    es = made(RecClient(), sock_path=path)
    _send(path, b"S")
    assert wait_for(lambda: es.fire_count == 1)
    regular = os.path.join(sockdir, "keep.txt")
    with open(regular, "w", encoding="utf-8") as f:
        f.write("data")
    with pytest.raises(OSError):
        EmergencyStop(RecClient(), sock_path=regular)
    with open(regular, encoding="utf-8") as f:
        assert f.read() == "data"


def test_close_removes_the_socket_file(sockdir: str) -> None:
    path = os.path.join(sockdir, "e.sock")
    es = EmergencyStop(RecClient(), sock_path=path)
    assert os.path.exists(path)
    es.close()
    assert not os.path.exists(path)


# ---- structure ----------


def test_module_imports_neither_the_bus_nor_asyncio() -> None:
    src = (ROOT / "src" / "aibrain" / "body" / "emergency.py").read_text(encoding="utf-8")
    names: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert "asyncio" not in names
    assert not {n for n in names if n.startswith("aibrain.core.bus") or n.endswith(".bus")}
