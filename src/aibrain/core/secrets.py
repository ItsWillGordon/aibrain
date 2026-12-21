"""Local token providers.

The core API bearer lives in the Keychain (service `aibrain-api-bearer`) with a 0600-file fallback.
The stop token is a 0600 file only: the stop path must never block on Keychain. No I/O at import.
"""

from __future__ import annotations

import errno
import os
import re
import stat
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from aibrain.core.config import Paths

CORE_TOKEN_SERVICE = "aibrain-api-bearer"  # noqa: S105 (an item name, not a secret)
STOP_TOKEN_FILE = "stop.token"  # noqa: S105 (a file name, not a secret)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

Runner = Callable[[Sequence[str], float], "tuple[int, str]"]
KEYCHAIN_TIMEOUT_S = 3.0  # one `security` lookup


class SecretError(Exception):
    """A token is missing or stored unsafely."""


class TokenProvider(Protocol):
    def get(self, name: str) -> str | None: ...


def _default_runner(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(  # noqa: S603 (fixed argv built by KeychainProvider, no shell)
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return 1, ""
    return proc.returncode, proc.stdout


class KeychainProvider:
    """Read-only Keychain lookup through an injectable runner (tests never call the real one)."""

    def __init__(self, runner: Runner | None = None, timeout_s: float = KEYCHAIN_TIMEOUT_S) -> None:
        self._runner: Runner = runner if runner is not None else _default_runner
        self._timeout = timeout_s

    def get(self, name: str) -> str | None:
        if not _NAME_RE.match(name):
            raise SecretError("invalid secret name")
        code, out = self._runner(
            ["/usr/bin/security", "find-generic-password", "-s", name, "-w"], self._timeout
        )
        value = out.strip()
        if code != 0 or not value:
            return None
        return value


MAX_SECRET_BYTES = 4096


class FileProvider:
    """Tokens as files: directory 0700, file 0600, owned by us, regular, not a symlink.

    Each of the two is opened once without following a symlink and every check is made on the
    open descriptor, which is also what is read: nothing is checked by path and then read by
    path, so swapping the file between a check and the read cannot change what was checked."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._dir = Path(directory)

    def get(self, name: str) -> str | None:
        if not _NAME_RE.match(name):
            raise SecretError("invalid secret name")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            dir_fd = os.open(self._dir, flags | os.O_DIRECTORY)
        except FileNotFoundError:
            return None
        except OSError as exc:  # ELOOP (a symlink), ENOTDIR, EACCES ...
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise SecretError(
                    "secrets directory must be a real directory with mode 0700"
                ) from None
            raise SecretError(f"secrets directory unreadable: {exc.strerror}") from None
        try:
            dst = os.fstat(dir_fd)
            if not stat.S_ISDIR(dst.st_mode) or stat.S_IMODE(dst.st_mode) != 0o700:
                raise SecretError("secrets directory must be a real directory with mode 0700")
            try:
                # O_NONBLOCK: opening a FIFO someone put there must not hang the caller
                fd = os.open(name, flags | os.O_NONBLOCK, dir_fd=dir_fd)
            except FileNotFoundError:
                return None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SecretError("secret file must be a regular file") from None
                raise SecretError(f"secret file unreadable: {exc.strerror}") from None
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode):
                    raise SecretError("secret file must be a regular file")
                if stat.S_IMODE(fst.st_mode) != 0o600:
                    raise SecretError("secret file mode must be 0600")
                if fst.st_uid != os.getuid():
                    raise SecretError("secret file must belong to the current user")
                raw = os.read(fd, MAX_SECRET_BYTES + 1)
            finally:
                os.close(fd)
        finally:
            os.close(dir_fd)
        if len(raw) > MAX_SECRET_BYTES:
            raise SecretError("secret file is too large")
        try:
            value = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise SecretError("secret file is not text") from None
        return value or None


def core_token(provider: TokenProvider, fallback: TokenProvider | None = None) -> str:
    """The core API bearer: primary provider first, then the optional fallback."""
    for prov in (provider, fallback):
        if prov is None:
            continue
        value = prov.get(CORE_TOKEN_SERVICE)
        if value:
            return value
    raise SecretError("core token not available")


def core_token_at_start(
    provider: TokenProvider,
    fallback: TokenProvider | None = None,
    *,
    total_s: float = 15.0,
    wait_s: float = 5.0,
    attempt_s: float = KEYCHAIN_TIMEOUT_S,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> str:
    """`core_token` for the core's own start : at login launchd may start the
    core while the Keychain is still slow to answer (the lookup has a 3 s timeout), and a single
    miss crashed the start with "core token not available". Retries within a monotonic deadline
    of `total_s` (15 s): another attempt is made only when its wait plus one full lookup
    (`attempt_s`) still ends by the deadline, so the whole read never exceeds `total_s` for
    lookups that respect their timeout. Then the same SecretError. Never logs the value."""
    import time

    pause = time.sleep if sleep is None else sleep
    now = time.monotonic if clock is None else clock
    deadline = now() + total_s
    while True:
        try:
            return core_token(provider, fallback)
        except SecretError:
            if now() + wait_s + attempt_s > deadline:
                raise
            pause(wait_s)


def stop_token(paths: Paths, stop_token_file: str = "secrets/stop.token") -> str:  # noqa: S107
    """The stop token from the file named by bridge.stop_token_file (relative = under the
    data root), never Keychain. Pass cfg.bridge.stop_token_file."""
    target = paths.resolve_file(stop_token_file)
    value = FileProvider(target.parent).get(target.name)
    if not value:
        raise SecretError("stop token not available")
    return value
