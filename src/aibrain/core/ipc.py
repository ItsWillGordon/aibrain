"""Length-prefixed msgspec frames over Unix sockets with a per-boot nonce handshake.

Frame = 4-byte big-endian length + payload. The client's first frame is the boot nonce; the server
answers b"OK" or closes without a reply. Sockets are 0600 inside a 0700 parent directory.
Until a peer has authenticated its one frame is capped at the nonce size (32 bytes), the
handshake has a timeout, and a server holds a bounded number of connections.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import os
import secrets
import stat
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import msgspec

T = TypeVar("T")

MAX_FRAME = 1 << 20
NONCE_BYTES = 32
MAX_CONNECTIONS = 16  # live connections per server; own workers are a handful
_OK = b"OK"


class IpcError(Exception):
    pass


class FrameTooLarge(IpcError):
    pass


class ConnectionClosed(IpcError):
    pass


class HandshakeRejected(IpcError):
    pass


class InsecureParent(IpcError):
    pass


def ensure_boot_nonce(path: Path) -> bytes:
    """Make a FRESH 32-byte nonce for this boot and publish it at `path` (call once per boot).

    Written to a temp file in the same directory (0600, fsync) and moved into place with os.replace,
    so a reader never sees a partial file and an old nonce is never reused. The temp file is removed
    if the write, fsync or replace raises. Read back after the replace: when a concurrent call (or
    an overlapping restart) replaced it first, this caller lost and raises IpcError instead of
    returning a nonce that is no longer on disk. Pass `nonce_path` to IpcServer so a later replace
    cannot leave a running server enforcing a stale value either.
    """
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    nonce = secrets.token_bytes(NONCE_BYTES)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(nonce)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    if not hmac.compare_digest(read_boot_nonce(path), nonce):
        raise IpcError(f"boot nonce {path.name} was replaced by a concurrent boot")
    return nonce


def read_boot_nonce(path: Path) -> bytes:
    """Read the boot nonce; refuses a symlink, foreign owner, group/other mode bits, bad length."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise IpcError(f"cannot open boot nonce {path.name}") from exc
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise IpcError(f"boot nonce {path.name} has unsafe ownership or mode")
        data = f.read(NONCE_BYTES + 1)
    if len(data) != NONCE_BYTES:
        raise IpcError(f"boot nonce {path.name} has the wrong length")
    return data


class Connection:
    """One framed connection (either end)."""

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, max_frame: int = MAX_FRAME
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._max = max_frame

    async def send_bytes(self, payload: bytes) -> None:
        if len(payload) > self._max:
            raise FrameTooLarge(f"frame of {len(payload)} bytes exceeds {self._max}")
        self._writer.write(len(payload).to_bytes(4, "big") + payload)
        await self._writer.drain()

    async def recv_bytes(self, limit: int | None = None) -> bytes:
        """One frame. `limit` lowers the cap for this frame only; a larger declared length is
        refused before a single byte of the body is read."""
        cap = self._max if limit is None else min(limit, self._max)
        try:
            size = int.from_bytes(await self._reader.readexactly(4), "big")
            if size > cap:
                raise FrameTooLarge(f"frame of {size} bytes exceeds {cap}")
            return await self._reader.readexactly(size)
        except asyncio.IncompleteReadError as exc:
            raise ConnectionClosed("peer closed the connection") from exc

    async def send(self, obj: Any) -> None:
        await self.send_bytes(msgspec.msgpack.encode(obj))

    async def recv(self, typ: type[T]) -> T:
        return msgspec.msgpack.decode(await self.recv_bytes(), type=typ)

    async def close(self) -> None:
        self._writer.close()
        with contextlib.suppress(OSError):
            await self._writer.wait_closed()


Handler = Callable[[Connection], Awaitable[None]]


class IpcServer:
    """UDS server. With `nonce_path` (production) the nonce it enforces is the one on disk.

    start() refuses (IpcError, before touching the socket) unless the file holds `nonce`, so the
    loser of a concurrent ensure_boot_nonce fails loudly; each handshake then compares against the
    file as it is now, so a later replace (overlapping restart) can never leave this server silently
    rejecting workers that read the file. An unreadable or unsafe file rejects (fail-closed).
    """

    def __init__(
        self,
        path: Path,
        nonce: bytes,
        handler: Handler,
        *,
        nonce_path: Path | None = None,
        max_frame: int = MAX_FRAME,
        handshake_timeout_s: float = 5.0,
        max_connections: int = MAX_CONNECTIONS,
    ) -> None:
        if max_connections < 1:
            raise ValueError("max_connections must be >= 1")
        self._max_conns = max_connections
        self._path = path
        self._nonce = nonce
        self._nonce_path = nonce_path
        self._handler = handler
        self._max = max_frame
        self._timeout = handshake_timeout_s
        self._server: asyncio.AbstractServer | None = None
        self._bound: tuple[int, int] | None = None  # (st_dev, st_ino) of the socket we bound
        self._conns: set[Connection] = set()

    def _expected_nonce(self) -> bytes:
        if self._nonce_path is None:
            return self._nonce
        return read_boot_nonce(self._nonce_path)

    async def start(self) -> None:
        parent = self._path.parent
        if stat.S_IMODE(parent.stat().st_mode) & 0o077:
            raise InsecureParent(f"{parent.name} must not be accessible to group or others")
        if not hmac.compare_digest(self._expected_nonce(), self._nonce):
            raise IpcError("boot nonce on disk is not this server's (a concurrent boot won)")
        if self._path.is_symlink() or self._path.exists():
            if not stat.S_ISSOCK(self._path.lstat().st_mode):
                raise IpcError(f"{self._path.name} exists and is not a socket")
            self._path.unlink()
        old = os.umask(0o077)
        try:
            # cleanup_socket=False (the 3.13+ default unlinks on server close): close() below owns
            # the inode-checked unlink; a closed listener leaves its file (3.12 behaviour)
            self._server = await asyncio.start_unix_server(
                self._serve, path=str(self._path), cleanup_socket=False
            )
        finally:
            os.umask(old)
        self._path.chmod(0o600)
        st = self._path.lstat()
        self._bound = (st.st_dev, st.st_ino)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = Connection(reader, writer, self._max)
        if len(self._conns) >= self._max_conns:
            await conn.close()  # over the cap: closed at once, nothing is read from it
            return
        self._conns.add(conn)
        try:
            async with asyncio.timeout(self._timeout):
                # before authentication the only frame a peer may send is the nonce: a larger
                # declared length closes the connection without reading its body
                presented = await conn.recv_bytes(limit=NONCE_BYTES)
            if not hmac.compare_digest(presented, self._expected_nonce()):
                return
            await conn.send_bytes(_OK)
            await self._handler(conn)
        except (TimeoutError, IpcError, ConnectionError):  # fmt: skip
            pass
        finally:
            self._conns.discard(conn)
            await conn.close()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            for conn in tuple(self._conns):  # py3.12 wait_closed() waits for live handlers
                await conn.close()
            await self._server.wait_closed()
            self._server = None
        bound, self._bound = self._bound, None
        if bound is None:
            return
        try:
            st = self._path.lstat()
        except FileNotFoundError:
            return
        if (st.st_dev, st.st_ino) == bound:  # never unlink a newer server's socket at our path
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()


async def connect(
    path: Path, nonce: bytes, *, max_frame: int = MAX_FRAME, timeout_s: float = 5.0
) -> Connection:
    """Connect and authenticate. Raises HandshakeRejected when the server refuses the nonce."""
    reader, writer = await asyncio.open_unix_connection(str(path))
    conn = Connection(reader, writer, max_frame)
    try:
        async with asyncio.timeout(timeout_s):
            await conn.send_bytes(nonce)
            ack = await conn.recv_bytes()
    except (TimeoutError, ConnectionClosed, ConnectionError) as exc:
        await conn.close()
        raise HandshakeRejected("server did not accept the boot nonce") from exc
    if ack != _OK:
        await conn.close()
        raise HandshakeRejected("unexpected handshake reply")
    return conn
