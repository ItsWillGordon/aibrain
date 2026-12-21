"""Token provider tests. The real Keychain is never called."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from aibrain.core.config import Paths
from aibrain.core.secrets import (
    FileProvider,
    KeychainProvider,
    SecretError,
    core_token,
    stop_token,
)

pytestmark = pytest.mark.unit


def _secret_dir(tmp_path: Path, dir_mode: int = 0o700) -> Path:
    d = tmp_path / "secrets"
    d.mkdir()
    d.chmod(dir_mode)
    return d


def _put(d: Path, name: str, value: str, mode: int = 0o600) -> Path:
    f = d / name
    f.write_text(value + "\n", encoding="utf-8")
    f.chmod(mode)
    return f


def test_file_provider_ok(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "stop.token", "example-stop-value")
    assert FileProvider(d).get("stop.token") == "example-stop-value"
    assert FileProvider(d).get("absent") is None


def test_file_provider_missing_dir(tmp_path: Path) -> None:
    assert FileProvider(tmp_path / "nope").get("x") is None


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o666, 0o400])
def test_file_mode_refused(tmp_path: Path, mode: int) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "t", "v", mode=mode)
    with pytest.raises(SecretError):
        FileProvider(d).get("t")


@pytest.mark.parametrize("mode", [0o755, 0o750, 0o770, 0o500])
def test_dir_mode_refused(tmp_path: Path, mode: int) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "t", "v")
    d.chmod(mode)
    try:
        with pytest.raises(SecretError):
            FileProvider(d).get("t")
    finally:
        d.chmod(0o700)


def test_symlink_refused(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    real = _put(tmp_path, "real", "v")
    os.symlink(real, d / "link")
    with pytest.raises(SecretError):
        FileProvider(d).get("link")


def test_bad_names_refused(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    for bad in ("../x", "a/b", "", ".hidden", "-s"):
        with pytest.raises(SecretError):
            FileProvider(d).get(bad)
        with pytest.raises(SecretError):
            KeychainProvider(runner=lambda a, t: (0, "x")).get(bad)


def test_empty_file_is_none(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "t", "")
    assert FileProvider(d).get("t") is None


def test_keychain_runner_fake() -> None:
    calls: list[Sequence[str]] = []

    def runner(argv: Sequence[str], timeout: float) -> tuple[int, str]:
        calls.append(list(argv))
        assert timeout > 0
        return 0, "example-core-token\n"

    prov = KeychainProvider(runner=runner)
    assert prov.get("aibrain-api-bearer") == "example-core-token"
    assert calls[0][-3:] == ["-s", "aibrain-api-bearer", "-w"] or "aibrain-api-bearer" in calls[0]
    assert KeychainProvider(runner=lambda a, t: (44, "")).get("aibrain-api-bearer") is None
    assert KeychainProvider(runner=lambda a, t: (0, "  \n")).get("aibrain-api-bearer") is None


def test_core_token_keychain_then_file(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "aibrain-api-bearer", "example-file-token")
    empty = KeychainProvider(runner=lambda a, t: (44, ""))
    assert core_token(empty, FileProvider(d)) == "example-file-token"
    full = KeychainProvider(runner=lambda a, t: (0, "example-kc-token\n"))
    assert core_token(full, FileProvider(d)) == "example-kc-token"
    with pytest.raises(SecretError):
        core_token(empty)


def test_stop_token_file_only(tmp_path: Path) -> None:
    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(tmp_path)})
    paths.secrets.mkdir()
    paths.secrets.chmod(0o700)
    with pytest.raises(SecretError):
        stop_token(paths)
    _put(paths.secrets, "stop.token", "example-stop-value")
    assert stop_token(paths) == "example-stop-value"


def test_default_runner_uses_subprocess_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import types

    seen: list[object] = []

    def fake_run(argv: object, **kw: object) -> object:
        seen.append(argv)
        return types.SimpleNamespace(returncode=0, stdout="example-kc\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert KeychainProvider().get("aibrain-api-bearer") == "example-kc"
    assert seen and kw_ok(seen[0])

    def timeout_run(argv: object, **kw: object) -> object:
        raise subprocess.TimeoutExpired("x", 1)

    monkeypatch.setattr(subprocess, "run", timeout_run)
    assert KeychainProvider().get("aibrain-api-bearer") is None


def kw_ok(argv: object) -> bool:
    return isinstance(argv, list) and "-s" in argv and "aibrain-api-bearer" in argv


def test_file_provider_os_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _secret_dir(tmp_path)
    real = os.open

    def deny_dir(p: object, *a: object, **k: object) -> int:
        if str(p) == str(d):
            raise PermissionError(13, "denied")
        return real(p, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", deny_dir)
    with pytest.raises(SecretError):
        FileProvider(d).get("t")
    monkeypatch.undo()
    _put(d, "t", "v")

    def deny_file(p: object, *a: object, **k: object) -> int:
        if str(p) == "t":
            raise PermissionError(13, "denied")
        return real(p, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", deny_file)
    with pytest.raises(SecretError):
        FileProvider(d).get("t")
    monkeypatch.undo()
    monkeypatch.setattr(os, "getuid", lambda: os.stat(d).st_uid + 1)
    with pytest.raises(SecretError):
        FileProvider(d).get("t")


def test_a_symlinked_secrets_directory_is_refused(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "t", "v")
    link = tmp_path / "link-dir"
    os.symlink(d, link)
    with pytest.raises(SecretError):
        FileProvider(link).get("t")


def test_a_file_swapped_for_a_symlink_is_refused(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    _put(d, "t", "v")
    other = _put(tmp_path, "other", "not-yours")
    assert FileProvider(d).get("t") == "v"
    (d / "t").unlink()
    os.symlink(other, d / "t")  # the swap an attacker with write access to the directory makes
    with pytest.raises(SecretError):
        FileProvider(d).get("t")


def test_one_open_decides_what_is_checked_and_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is opened exactly once, never stat'ed or read by path: replacing the path right
    after the open cannot change what was checked, because the same descriptor is read."""
    d = _secret_dir(tmp_path)
    _put(d, "t", "checked-value")
    other = _put(tmp_path, "other", "swapped-value")
    real_open, real_fstat = os.open, os.fstat
    opens: list[str] = []
    swapped: list[bool] = []

    def spy_open(p: object, *a: object, **k: object) -> int:
        opens.append(str(p))
        return real_open(p, *a, **k)  # type: ignore[arg-type]

    def swap_then_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if opens and opens[-1] == "t" and not swapped:
            swapped.append(True)
            os.unlink(d / "t")  # the path now names another file; the open descriptor does not
            os.symlink(other, d / "t")
        return st

    def no_path_stat(*a: object, **k: object) -> os.stat_result:
        raise AssertionError("FileProvider must not stat by path")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "fstat", swap_then_fstat)
    monkeypatch.setattr(os, "lstat", no_path_stat)
    assert FileProvider(d).get("t") == "checked-value"
    assert opens == [str(d), "t"] and swapped == [True]


def test_a_fifo_or_an_oversize_file_is_refused(tmp_path: Path) -> None:
    d = _secret_dir(tmp_path)
    os.mkfifo(d / "pipe", 0o600)
    with pytest.raises(SecretError):
        FileProvider(d).get("pipe")
    _put(d, "big", "x" * 5000)
    with pytest.raises(SecretError):
        FileProvider(d).get("big")


def test_stop_token_honours_configured_file(tmp_path: Path) -> None:
    from aibrain.core.config import default_config, load_config

    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(tmp_path)})
    alt = tmp_path / "altsecrets"
    alt.mkdir()
    alt.chmod(0o700)
    _put(alt, "my.token", "example-alt-value")
    cfgfile = tmp_path / "config.toml"
    cfgfile.write_text('[bridge]\nstop_token_file = "altsecrets/my.token"\n', encoding="utf-8")
    cfgfile.chmod(0o600)
    cfg = load_config(cfgfile)
    # relative TOML value resolves under the data root
    assert stop_token(paths, cfg.bridge.stop_token_file) == "example-alt-value"
    # an absolute value is refused (confined to the data root)
    with pytest.raises(ValueError):
        stop_token(paths, str(alt / "my.token"))
    # the default config reads the default file, resolved the same way
    paths.secrets.mkdir()
    paths.secrets.chmod(0o700)
    _put(paths.secrets, "stop.token", "example-default-value")
    assert (
        stop_token(paths, default_config(paths).bridge.stop_token_file) == "example-default-value"
    )


def test_stop_token_never_touches_keychain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import subprocess

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("subprocess used on the stop path")

    monkeypatch.setattr(subprocess, "run", boom)
    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(tmp_path)})
    paths.secrets.mkdir()
    paths.secrets.chmod(0o700)
    _put(paths.secrets, "stop.token", "example-stop-value")
    assert stop_token(paths) == "example-stop-value"
