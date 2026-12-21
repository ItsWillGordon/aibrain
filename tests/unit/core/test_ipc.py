import asyncio
import contextlib
import os
import shutil
import stat
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import msgspec
import pytest
import pytest_asyncio

from aibrain.core import events as ev
from aibrain.core import ipc

pytestmark = pytest.mark.unit


@pytest.fixture
def sockdir() -> AsyncIterator[Path]:  # type: ignore[type-arg]
    d = tempfile.mkdtemp(dir="/tmp", prefix="ab")  # short path: UDS limit is ~104 bytes
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


class Echo(msgspec.Struct):
    n: int
    s: str


@pytest_asyncio.fixture
async def server(sockdir: Path) -> AsyncIterator[tuple[ipc.IpcServer, Path, bytes]]:
    nonce_path = sockdir / "boot.nonce"
    nonce = ipc.ensure_boot_nonce(nonce_path)
    path = sockdir / "s.sock"

    async def handler(conn: ipc.Connection) -> None:
        while True:
            raw = await conn.recv_bytes()  # ends via ConnectionClosed when the client leaves
            await conn.send_bytes(raw)

    srv = ipc.IpcServer(
        path, nonce, handler, nonce_path=nonce_path, max_frame=1024, handshake_timeout_s=0.3
    )
    await srv.start()
    yield srv, path, nonce
    await srv.close()


def test_nonce_fresh_each_boot_0600_and_readable(sockdir: Path) -> None:
    p = sockdir / "n" / "boot.nonce"
    a = ipc.ensure_boot_nonce(p)
    assert len(a) == 32 and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    assert ipc.read_boot_nonce(p) == a
    b = ipc.ensure_boot_nonce(p)  # next boot: never the old nonce
    assert b != a and ipc.read_boot_nonce(p) == b
    assert [x.name for x in p.parent.iterdir()] == ["boot.nonce"]  # no temp file left behind


def test_nonce_reader_refuses_wrong_length(sockdir: Path) -> None:
    p = sockdir / "boot.nonce"
    p.write_bytes(b"short")
    p.chmod(0o600)
    with pytest.raises(ipc.IpcError, match="length"):
        ipc.read_boot_nonce(p)
    p.write_bytes(bytes(33))
    with pytest.raises(ipc.IpcError, match="length"):
        ipc.read_boot_nonce(p)


def test_nonce_reader_refuses_loose_mode(sockdir: Path) -> None:
    p = sockdir / "boot.nonce"
    ipc.ensure_boot_nonce(p)
    for mode in (0o640, 0o604, 0o660):
        p.chmod(mode)
        with pytest.raises(ipc.IpcError, match="mode"):
            ipc.read_boot_nonce(p)


def test_nonce_reader_refuses_symlink_and_missing(sockdir: Path) -> None:
    real = sockdir / "real.nonce"
    ipc.ensure_boot_nonce(real)
    link = sockdir / "link.nonce"
    link.symlink_to(real)
    with pytest.raises(ipc.IpcError, match="open"):
        ipc.read_boot_nonce(link)
    with pytest.raises(ipc.IpcError, match="open"):
        ipc.read_boot_nonce(sockdir / "absent")


def test_nonce_reader_refuses_foreign_owner_and_non_regular(
    sockdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = sockdir / "boot.nonce"
    ipc.ensure_boot_nonce(p)
    other_uid = os.getuid() + 1
    monkeypatch.setattr(ipc.os, "getuid", lambda: other_uid)
    with pytest.raises(ipc.IpcError, match="ownership"):
        ipc.read_boot_nonce(p)
    monkeypatch.undo()
    fifo = sockdir / "fifo"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(ipc.IpcError, match="ownership"):
        ipc.read_boot_nonce(fifo)


@pytest.mark.asyncio
async def test_round_trip_and_modes(server: tuple[ipc.IpcServer, Path, bytes]) -> None:
    _, path, nonce = server
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_ISSOCK(path.stat().st_mode)
    conn = await ipc.connect(path, nonce, max_frame=1024)
    await conn.send(Echo(n=7, s="hi"))
    assert await conn.recv(Echo) == Echo(n=7, s="hi")
    event = ev.Announce(ts_ns=1, trace_id="t", kind="k", text_key="x")
    await conn.send_bytes(ev.encode(event))
    assert ev.decode(await conn.recv_bytes()) == event
    await conn.send_bytes(b"")
    assert await conn.recv_bytes() == b""
    await conn.close()


@pytest.mark.asyncio
async def test_bad_nonce_rejected(server: tuple[ipc.IpcServer, Path, bytes]) -> None:
    _, path, nonce = server
    with pytest.raises(ipc.HandshakeRejected):
        await ipc.connect(path, bytes(32), max_frame=1024)
    with pytest.raises(ipc.HandshakeRejected):
        await ipc.connect(path, nonce[:5], max_frame=1024)
    good = await ipc.connect(path, nonce, max_frame=1024)  # server still serves valid peers
    await good.close()


@pytest.mark.wallclock
@pytest.mark.asyncio
async def test_silent_client_times_out(server: tuple[ipc.IpcServer, Path, bytes]) -> None:
    _, path, _ = server
    reader, writer = await asyncio.open_unix_connection(str(path))
    assert await reader.read() == b""  # server hung up after handshake_timeout_s
    writer.close()


@pytest.mark.asyncio
async def test_oversize_frame_rejected_both_ways(server: tuple[ipc.IpcServer, Path, bytes]) -> None:
    _, path, nonce = server
    conn = await ipc.connect(path, nonce, max_frame=1024)
    with pytest.raises(ipc.FrameTooLarge):
        await conn.send_bytes(bytes(1025))
    await conn.close()
    # a hostile peer that bypasses the sender-side check: the server refuses on the header alone
    reader, writer = await asyncio.open_unix_connection(str(path))
    raw = ipc.Connection(reader, writer, max_frame=10_000)
    await raw.send_bytes(nonce)
    assert await raw.recv_bytes() == b"OK"
    await raw.send_bytes(bytes(2000))
    with pytest.raises(ipc.ConnectionClosed):
        await raw.recv_bytes()  # server dropped the connection instead of buffering 2000 bytes
    await raw.close()


@pytest.mark.asyncio
async def test_client_rejects_oversize_reply_and_truncated_frame(sockdir: Path) -> None:
    path = sockdir / "s.sock"

    async def raw_server(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await r.readexactly(4 + 32)
        w.write((10_000).to_bytes(4, "big"))
        await w.drain()
        w.close()

    srv = await asyncio.start_unix_server(raw_server, path=str(path))
    with pytest.raises(ipc.FrameTooLarge):
        await ipc.connect(path, bytes(32), max_frame=100)
    srv.close()
    await srv.wait_closed()
    path.unlink(missing_ok=True)  # 3.13+ asyncio removes its own socket file on close

    async def truncating(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await r.readexactly(4 + 32)
        w.write((10).to_bytes(4, "big") + b"abc")
        await w.drain()
        w.close()

    srv = await asyncio.start_unix_server(truncating, path=str(path))
    with pytest.raises(ipc.HandshakeRejected):
        await ipc.connect(path, bytes(32), max_frame=100)
    srv.close()
    await srv.wait_closed()


@pytest.mark.wallclock
@pytest.mark.asyncio
async def test_unexpected_ack_rejected(sockdir: Path) -> None:
    path = sockdir / "s.sock"

    async def no(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await r.readexactly(4 + 32)
        w.write((2).to_bytes(4, "big") + b"NO")
        await w.drain()
        await asyncio.sleep(0.2)
        w.close()

    srv = await asyncio.start_unix_server(no, path=str(path))
    with pytest.raises(ipc.HandshakeRejected):
        await ipc.connect(path, bytes(32))
    srv.close()
    await srv.wait_closed()


@pytest.mark.wallclock
@pytest.mark.asyncio
async def test_connect_handshake_timeout(sockdir: Path) -> None:
    path = sockdir / "s.sock"

    async def mute(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await asyncio.sleep(0.5)
        w.close()

    srv = await asyncio.start_unix_server(mute, path=str(path))
    with pytest.raises(ipc.HandshakeRejected):
        await ipc.connect(path, bytes(32), timeout_s=0.05)
    srv.close()
    await srv.wait_closed()


@pytest.mark.asyncio
async def test_refuses_loose_parent(sockdir: Path) -> None:
    os.chmod(sockdir, 0o750)  # noqa: S103
    srv = ipc.IpcServer(sockdir / "s.sock", bytes(32), _noop)
    with pytest.raises(ipc.InsecureParent):
        await srv.start()
    os.chmod(sockdir, 0o707)  # noqa: S103
    with pytest.raises(ipc.InsecureParent):
        await srv.start()


async def _noop(conn: ipc.Connection) -> None:
    return None


@pytest.mark.asyncio
async def test_socket_mode_0600_even_under_loose_umask(sockdir: Path) -> None:
    old = os.umask(0o000)
    try:
        srv = ipc.IpcServer(sockdir / "s.sock", bytes(32), _noop)
        await srv.start()
        assert stat.S_IMODE((sockdir / "s.sock").stat().st_mode) == 0o600
        assert os.umask(0o000) == 0o000  # start() restored the caller's umask
        await srv.close()
        assert not (sockdir / "s.sock").exists()
    finally:
        os.umask(old)


@pytest.mark.asyncio
async def test_stale_socket_replaced_but_regular_file_refused(sockdir: Path) -> None:
    path = sockdir / "s.sock"
    first = ipc.IpcServer(path, bytes(32), _noop)
    await first.start()
    # simulate a crash: the socket file stays behind, the listener is gone
    assert first._server is not None
    first._server.close()
    await first._server.wait_closed()
    assert path.exists()
    second = ipc.IpcServer(path, bytes(32), _noop)
    await second.start()
    await second.close()
    await first.close()  # closing twice and unlinking a missing file is harmless

    path.write_bytes(b"not a socket")
    third = ipc.IpcServer(path, bytes(32), _noop)
    with pytest.raises(ipc.IpcError):
        await third.start()
    assert path.read_bytes() == b"not a socket"
    link = sockdir / "l.sock"
    link.symlink_to(path)
    fourth = ipc.IpcServer(link, bytes(32), _noop)
    with pytest.raises(ipc.IpcError):
        await fourth.start()


@pytest.mark.asyncio
async def test_close_with_live_connection_does_not_hang(
    server: tuple[ipc.IpcServer, Path, bytes],
) -> None:
    srv, path, nonce = server
    conn = await ipc.connect(path, nonce, max_frame=1024)
    await asyncio.wait_for(srv.close(), timeout=3)
    with pytest.raises(ipc.ConnectionClosed):
        await conn.recv_bytes()
    await conn.close()


@pytest.mark.asyncio
async def test_close_is_idempotent(sockdir: Path) -> None:
    srv = ipc.IpcServer(sockdir / "s.sock", bytes(32), _noop)
    await srv.close()  # never started
    await srv.start()
    await srv.close()
    await srv.close()


def test_nonce_publish_is_atomic_never_in_place(
    sockdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = sockdir / "boot.nonce"
    a = ipc.ensure_boot_nonce(p)
    ino = p.stat().st_ino
    with open(p, "rb") as held:  # a reader that opened the previous file
        b = ipc.ensure_boot_nonce(p)
        assert held.read() == a  # replaced by rename, never truncated or rewritten in place
    assert p.stat().st_ino != ino and ipc.read_boot_nonce(p) == b

    def failing_fsync(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ipc.os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="disk full"):
        ipc.ensure_boot_nonce(p)
    monkeypatch.undo()
    assert ipc.read_boot_nonce(p) == b  # the published nonce is intact after a failed publish
    assert [x.name for x in sockdir.iterdir()] == ["boot.nonce"]  # temp file removed


def test_concurrent_publish_loser_fails_loudly(
    sockdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = sockdir / "boot.nonce"
    real_replace = os.replace
    winner: list[bytes] = []

    def racing_replace(src: Path, dst: Path) -> None:
        real_replace(src, dst)
        monkeypatch.setattr(ipc.os, "replace", real_replace)
        winner.append(ipc.ensure_boot_nonce(p))  # the other boot replaces right after us

    monkeypatch.setattr(ipc.os, "replace", racing_replace)
    with pytest.raises(ipc.IpcError, match="concurrent"):
        ipc.ensure_boot_nonce(p)
    assert ipc.read_boot_nonce(p) == winner[0]
    assert [x.name for x in sockdir.iterdir()] == ["boot.nonce"]


@pytest.mark.asyncio
async def test_server_enforces_the_nonce_on_disk(sockdir: Path) -> None:
    p = sockdir / "boot.nonce"
    path = sockdir / "s.sock"
    lost = ipc.ensure_boot_nonce(p)
    won = ipc.ensure_boot_nonce(p)
    loser = ipc.IpcServer(path, lost, _noop, nonce_path=p)
    with pytest.raises(ipc.IpcError, match="not this server"):
        await loser.start()
    assert not path.exists()  # refused before touching the socket path
    srv = ipc.IpcServer(path, won, _noop, nonce_path=p, handshake_timeout_s=0.3)
    await srv.start()
    try:
        conn = await ipc.connect(path, won, timeout_s=1)
        await conn.close()
        newer = ipc.ensure_boot_nonce(p)  # an overlapping restart replaced the file
        conn = await ipc.connect(path, newer, timeout_s=1)  # a worker reading the file gets in
        await conn.close()
        with pytest.raises(ipc.HandshakeRejected):
            await ipc.connect(path, won, timeout_s=1)
        p.unlink()
        with pytest.raises(ipc.HandshakeRejected):
            await ipc.connect(path, newer, timeout_s=1)  # no file: fail-closed
    finally:
        await srv.close()


@pytest.mark.asyncio
async def test_close_leaves_a_newer_servers_socket(sockdir: Path) -> None:
    path = sockdir / "s.sock"
    old = ipc.IpcServer(path, bytes(32), _noop)
    await old.start()
    new = ipc.IpcServer(path, bytes(32), _noop)
    await new.start()  # overlapping restart: replaced the old socket file
    await old.close()
    assert path.exists() and stat.S_ISSOCK(path.lstat().st_mode)
    conn = await ipc.connect(path, bytes(32), timeout_s=1)
    await conn.close()
    await new.close()
    assert not path.exists()


@pytest.mark.wallclock
@pytest.mark.asyncio
async def test_a_pre_auth_frame_over_the_nonce_size_is_dropped_on_its_header(
    server: tuple[ipc.IpcServer, Path, bytes], sockdir: Path
) -> None:
    """Before the handshake the cap is 32 bytes, whatever max_frame is (1024 here): the server
    closes on the 4-byte header and never waits for, or buffers, the body."""
    del server
    nonce_path = sockdir / "boot2.nonce"
    nonce = ipc.ensure_boot_nonce(nonce_path)
    path = sockdir / "s2.sock"

    async def handler(conn: ipc.Connection) -> None:
        await conn.recv_bytes()

    # a long handshake timeout: only the header check can explain a prompt hang-up
    srv = ipc.IpcServer(
        path, nonce, handler, nonce_path=nonce_path, max_frame=1024, handshake_timeout_s=30.0
    )
    await srv.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(path))
        writer.write((33).to_bytes(4, "big"))  # header only: no body is ever sent
        await writer.drain()
        async with asyncio.timeout(5.0):
            assert await reader.read() == b""
        writer.close()
        reader, writer = await asyncio.open_unix_connection(str(path))
        writer.write((1024).to_bytes(4, "big") + bytes(1024))  # within max_frame, still refused
        await writer.drain()
        async with asyncio.timeout(5.0):
            assert await reader.read() == b""
        writer.close()
        good = await ipc.connect(path, nonce, max_frame=1024)  # valid peers are still served
        await good.close()
    finally:
        await srv.close()


@pytest.mark.asyncio
async def test_connections_over_the_cap_are_closed_at_once(sockdir: Path) -> None:
    nonce_path = sockdir / "boot.nonce"
    nonce = ipc.ensure_boot_nonce(nonce_path)
    path = sockdir / "s.sock"
    seen: list[ipc.Connection] = []

    async def handler(conn: ipc.Connection) -> None:
        seen.append(conn)
        with contextlib.suppress(ipc.IpcError):
            await conn.recv_bytes()

    srv = ipc.IpcServer(
        path, nonce, handler, nonce_path=nonce_path, handshake_timeout_s=5.0, max_connections=2
    )
    await srv.start()
    try:
        a = await ipc.connect(path, nonce)
        # an unauthenticated, silent connection counts toward the cap too
        _, idle_writer = await asyncio.open_unix_connection(str(path))
        await asyncio.sleep(0.05)
        with pytest.raises(ipc.HandshakeRejected):
            await ipc.connect(path, nonce, timeout_s=1.0)  # third: closed before the handshake
        assert len(seen) == 1
        idle_writer.close()
        await a.close()
        for _ in range(100):  # the slots free once the server has seen both go
            await asyncio.sleep(0.01)
            try:
                b = await ipc.connect(path, nonce, timeout_s=1.0)
            except ipc.HandshakeRejected:
                continue
            await b.close()
            break
        else:
            pytest.fail("the cap never freed a slot")
    finally:
        await srv.close()


def test_the_connection_cap_must_be_positive(sockdir: Path) -> None:
    async def handler(conn: ipc.Connection) -> None:
        return None

    with pytest.raises(ValueError):
        ipc.IpcServer(sockdir / "s.sock", bytes(32), handler, max_connections=0)
