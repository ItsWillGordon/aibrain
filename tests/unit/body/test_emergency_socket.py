"""EmergencyStop socket: a silent local client must never delay another client's STOP. An
earlier version served one connection at a time with a 0.5 s read timeout, so a client that
connected and sent nothing held up the next client's STOP for up to 0.5 s.

Real unix sockets and real threads (the producer is a local process on run/emergency.sock); the
stop client is a recorder.
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from aibrain.body.emergency import (
    CONN_READ_TIMEOUT_S,
    MAX_CONNECTIONS,
    EmergencyStop,
)
from tests.unit.body.wallclock import within

pytestmark = pytest.mark.unit


class Rec:
    def __init__(self) -> None:
        self.times: list[float] = []
        self._lock = threading.Lock()

    def stop(self, timeout: float = 0.02) -> bool:
        del timeout
        with self._lock:
            self.times.append(time.monotonic())
        return True


def wait_for(cond: Callable[[], bool], timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


@pytest.fixture
def sockdir() -> Iterator[str]:
    d = tempfile.mkdtemp(prefix="ems")  # short path: the AF_UNIX limit is 104 bytes
    yield d
    for name in os.listdir(d):
        os.unlink(os.path.join(d, name))
    os.rmdir(d)


@pytest.fixture
def served(sockdir: str) -> Iterator[tuple[EmergencyStop, Rec, str]]:
    path = os.path.join(sockdir, "e.sock")
    rec = Rec()
    es = EmergencyStop(rec, sock_path=path)
    assert wait_for(lambda: os.path.exists(path))
    yield es, rec, path
    es.close()


def connect(path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(2.0)
    s.connect(path)
    return s


@pytest.mark.wallclock
def test_a_silent_client_does_not_delay_another_clients_stop(
    served: tuple[EmergencyStop, Rec, str],
) -> None:
    _, rec, path = served
    silent = connect(path)  # connected, sends nothing
    try:
        time.sleep(0.05)  # the silent connection is being served (and waiting for its byte)
        t0 = time.monotonic()
        with connect(path) as stopper:
            stopper.sendall(b"S")
            assert wait_for(lambda: bool(rec.times), timeout=1.0)
        assert rec.times[0] - t0 < within(0.05), "the STOP waited behind the silent client"
    finally:
        silent.close()


def test_a_stop_after_a_slow_byte_client_and_a_hang_up_both_fire_in_order(
    served: tuple[EmergencyStop, Rec, str],
) -> None:
    es, rec, path = served
    silent = connect(path)
    hangup = connect(path)
    hangup.close()  # recv returns EOF: fires nothing
    time.sleep(0.05)
    assert es.fire_count == 0
    with connect(path) as stopper:
        stopper.sendall(b"S")
        assert wait_for(lambda: len(rec.times) >= 3, timeout=1.0)  # the whole first burst
    time.sleep(0.05)
    assert es.fire_count == 1
    silent.sendall(b"S")  # the slow client's byte arrives later (< 0.5 s) and starts a new burst
    assert wait_for(lambda: es.fire_count == 2, timeout=1.0)
    silent.close()


def test_the_read_timeout_stays_and_frees_the_slot(served: tuple[EmergencyStop, Rec, str]) -> None:
    es, rec, path = served
    silent = connect(path)
    time.sleep(CONN_READ_TIMEOUT_S + 0.2)
    assert silent.recv(1) == b""  # the server dropped the silent client after its read timeout
    silent.close()
    with connect(path) as stopper:
        stopper.sendall(b"S")
        assert wait_for(lambda: es.fire_count == 1, timeout=1.0)
    assert rec.times


@pytest.mark.wallclock
def test_connections_over_the_bound_are_closed_at_once_and_a_stop_still_fires(
    served: tuple[EmergencyStop, Rec, str],
) -> None:
    es, rec, path = served
    held = [connect(path) for _ in range(MAX_CONNECTIONS)]
    try:
        time.sleep(0.05)  # all MAX_CONNECTIONS are admitted and waiting
        extra = connect(path)
        extra.settimeout(0.2)  # well under the 0.5 s read timeout: closed at once, not timed out
        assert extra.recv(1) == b""
        extra.close()
        assert es.fire_count == 0
        # a held connection (already admitted) can still stop immediately
        t0 = time.monotonic()
        held[0].sendall(b"S")
        assert wait_for(lambda: bool(rec.times), timeout=1.0)
        assert rec.times[0] - t0 < within(0.05)
    finally:
        for s in held:
            s.close()
    # after the held connections end, new clients are admitted again
    assert wait_for(lambda: _admits(path), timeout=2.0)


def _admits(path: str) -> bool:
    with connect(path) as s:
        s.settimeout(0.1)
        try:
            return s.recv(1) != b""
        except TimeoutError:
            return True  # still open and waiting for its byte: admitted


@pytest.mark.wallclock
def test_close_with_silent_clients_returns_promptly_and_fires_nothing(sockdir: str) -> None:
    path = os.path.join(sockdir, "e.sock")
    rec = Rec()
    es = EmergencyStop(rec, sock_path=path)
    assert wait_for(lambda: os.path.exists(path))
    silent = [connect(path) for _ in range(3)]
    time.sleep(0.05)
    t0 = time.monotonic()
    es.close()
    assert time.monotonic() - t0 < within(0.4)
    assert es.fire_count == 0 and not rec.times
    for s in silent:
        s.close()
