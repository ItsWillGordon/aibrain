"""EmergencyStop: the STOP that needs nothing but a socket write.

A blocking client on its own OS thread wraps a pre-opened, stop-only bridge connection
(anything that fits `StopClient`). `fire(reason)` may be called from any thread, a signal
handler or a loop callback; it takes no lock, allocates no task and never touches an event
loop: it appends the reason to a deque, sets a flag and writes one byte to a self-pipe that
wakes the worker thread.
This module imports neither asyncio nor the bus: the bus is notification only, and the
emitter of a stop calls `fire()` BEFORE it publishes anything.

`fire()` is idempotent: requests that arrive before the last frame of a burst join that burst
(three stops 20 ms apart); one that arrives after it starts a fresh burst. When every frame of a
burst failed and the client can reopen, one reopen and one more stop follow the burst. While idle
the worker keeps the connection open (reconnect backoff 1 s).

`run/emergency.sock` (mode 0600, optional `sock_path`) accepts the single byte ``S`` from the
supervisor, the CLI and the status page and fires; any other byte is ignored. Each connection is
served on its own thread (at most 8; an extra one is closed at once; read timeout 0.5 s), so a
silent client never delays another client's STOP.
"""

from __future__ import annotations

import collections
import contextlib
import os
import select
import socket
import stat
import threading
import time
from collections.abc import Callable
from typing import Protocol

STOP_FRAMES = 3
FRAME_GAP_S = 0.02
STOP_TIMEOUT_S = 0.02  # wait this long for the ACK
RECONNECT_S = 1.0
_IDLE_TICK_S = 0.25
SOCKET_STOP_BYTE = b"S"
MAX_CONNECTIONS = 8  # live socket connections; an extra one is closed at once
CONN_READ_TIMEOUT_S = 0.5  # a client that sends nothing is dropped after this
OVERFLOW_READ_TIMEOUT_S = 0.1  # a connection over the limit gets one short read before the close


class StopClient(Protocol):
    """The part of a stop-only link client this module needs; `open`, `close` and `is_open` are
    optional."""

    def stop(self, timeout: float = ...) -> bool: ...


class EmergencyStop:
    """See the module docstring. The worker thread starts in the constructor."""

    def __init__(
        self,
        client: StopClient,
        *,
        sock_path: str | os.PathLike[str] | None = None,
        count: int = STOP_FRAMES,
        gap_s: float = FRAME_GAP_S,
        timeout_s: float = STOP_TIMEOUT_S,
        on_fired: Callable[[str], None] | None = None,
    ) -> None:
        if count < 1 or gap_s < 0.0 or timeout_s <= 0.0:
            raise ValueError("count >= 1, gap_s >= 0 and timeout_s > 0 are required")
        self._client = client
        self._count = count
        self._gap_s = gap_s
        self._timeout_s = timeout_s
        self._on_fired = on_fired
        self._reasons: collections.deque[str] = collections.deque(maxlen=64)
        self._pending = False
        self._closed = False
        self._closing = threading.Event()
        self._fire_count = 0  # bursts started
        self._last_ok: bool | None = None  # did any frame of the last burst get through
        self._next_open = 0.0
        self._rfd, self._wfd = os.pipe()
        os.set_blocking(self._rfd, False)
        os.set_blocking(self._wfd, False)
        self._sock_path = os.fspath(sock_path) if sock_path is not None else None
        self._listener: socket.socket | None = None
        self._conn_lock = threading.Lock()  # guards _conns (accept path only, never fire())
        self._conns: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        if self._sock_path is not None:
            self._listener = self._bind(self._sock_path)
            self._threads.append(
                threading.Thread(target=self._serve, name="emergency-sock", daemon=True)
            )
        self._threads.append(
            threading.Thread(target=self._worker, name="emergency-stop", daemon=True)
        )
        for t in self._threads:
            t.start()

    # ---- the stop path ----------

    def fire(self, reason: str = "stop") -> None:
        """Request a STOP burst. Safe from any thread or signal handler; never blocks, never
        raises, never touches an event loop."""
        if self._closed:
            return
        try:
            self._reasons.append(str(reason)[:64])
            self._pending = True
            with contextlib.suppress(BlockingIOError, OSError):  # a byte is already waiting
                os.write(self._wfd, b"x")
        except Exception:  # noqa: S110 - nothing here may fail a stop
            pass

    @property
    def fire_count(self) -> int:
        """Bursts started so far (the loop side reads it to trip its own halted latch)."""
        return self._fire_count

    @property
    def last_ok(self) -> bool | None:
        """True when at least one frame of the latest finished burst was acknowledged."""
        return self._last_ok

    def close(self) -> None:
        """Stop the threads, close the socket and remove the socket file. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._closing.set()
        with contextlib.suppress(OSError):
            os.write(self._wfd, b"x")
        listener = self._listener
        if listener is not None:
            with contextlib.suppress(OSError):
                listener.close()
        with self._conn_lock:
            live = list(self._conns)
        for conn in live:  # wake a handler blocked in recv: it reads EOF and fires nothing
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=1.0)
        for fd in (self._rfd, self._wfd):
            with contextlib.suppress(OSError):
                os.close(fd)
        client_close = getattr(self._client, "close", None)
        if callable(client_close):
            with contextlib.suppress(Exception):
                client_close()
        if self._sock_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(self._sock_path)

    # ---- worker thread ----------

    def _worker(self) -> None:
        self._keep_open()
        while not self._closed:
            try:
                ready, _, _ = select.select([self._rfd], [], [], _IDLE_TICK_S)
            except (OSError, ValueError):  # fmt: skip
                return
            if ready:
                with contextlib.suppress(BlockingIOError, OSError):
                    os.read(self._rfd, 4096)
            if self._closed:
                return
            if self._pending:
                self._burst()
            else:
                self._keep_open()

    def _burst(self) -> None:
        reasons = [self._reasons.popleft() for _ in range(len(self._reasons))]
        reason = reasons[-1] if reasons else "stop"
        self._fire_count += 1
        any_ok = False
        for i in range(self._count):
            if i == self._count - 1:
                # a fire after this point is not covered by the frames still to come
                self._pending = False
            any_ok = self._send() or any_ok
            if i < self._count - 1 and self._closing.wait(self._gap_s):
                break
        if not any_ok and self._try_open():
            any_ok = self._send()
        self._last_ok = any_ok
        callback = self._on_fired
        if callback is not None:
            with contextlib.suppress(Exception):
                callback(reason)

    def _send(self) -> bool:
        try:
            return bool(self._client.stop(self._timeout_s))
        except Exception:
            return False

    def _try_open(self) -> bool:
        """Open the pre-opened connection when the client can; True when it is open afterwards."""
        opener = getattr(self._client, "open", None)
        if not callable(opener):
            return False
        try:
            opener()
        except Exception:
            self._next_open = time.monotonic() + RECONNECT_S
            return False
        return True

    def _keep_open(self) -> None:
        is_open = getattr(self._client, "is_open", None)
        if is_open is None or bool(is_open) or time.monotonic() < self._next_open:
            return
        self._try_open()

    # ---- run/emergency.sock ----------

    @staticmethod
    def _bind(path: str) -> socket.socket:
        try:
            if stat.S_ISSOCK(os.lstat(path).st_mode):
                os.unlink(path)  # a leftover of a dead process; never delete anything else
        except FileNotFoundError:
            pass
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            s.bind(path)
        except OSError:
            s.close()
            raise
        finally:
            os.umask(old)
        os.chmod(path, 0o600)
        s.listen(8)
        s.settimeout(0.2)
        return s

    def _serve(self) -> None:
        listener = self._listener
        if listener is None:
            return
        while not self._closed:
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._conn_lock:
                admitted = len(self._conns) < MAX_CONNECTIONS and not self._closed
                if admitted:
                    self._conns.add(conn)
            if not admitted:
                self._refuse(conn)
                continue
            try:
                threading.Thread(
                    target=self._handle, args=(conn,), name="emergency-conn", daemon=True
                ).start()
            except Exception:  # no thread to be had: serve this one inline
                self._handle(conn)

    def _refuse(self, conn: socket.socket) -> None:
        """A connection over the limit is not dropped blind: one frame is read for at most
        OVERFLOW_READ_TIMEOUT_S and a STOP in it is honoured before the close."""
        data = b""
        try:
            conn.settimeout(OVERFLOW_READ_TIMEOUT_S)
            data = conn.recv(1)
        except OSError:
            data = b""
        finally:
            with contextlib.suppress(OSError):
                conn.close()
        if data == SOCKET_STOP_BYTE:
            self.fire("socket")

    def _handle(self, conn: socket.socket) -> None:
        try:
            with conn:
                conn.settimeout(CONN_READ_TIMEOUT_S)
                try:
                    data = conn.recv(1)
                except OSError:
                    return
                if data == SOCKET_STOP_BYTE:
                    self.fire("socket")
        finally:
            with self._conn_lock:
                self._conns.discard(conn)
