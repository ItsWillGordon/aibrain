"""Config and Paths tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from aibrain.core.config import (
    BrainConfig,
    ConfigError,
    Paths,
    default_config,
    find_repo_root,
    load_config,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "src" / "aibrain" / "core" / "config.example.toml"


def _write(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    p.chmod(mode)
    return p


def test_defaults() -> None:
    cfg = BrainConfig()
    assert cfg.bridge.host == "127.0.0.1" and cfg.bridge.port == 47178
    assert cfg.body.max_axis == 0.4 and cfg.body.max_burst_s == 1.5
    assert cfg.body.refresh_hz == 15 and cfg.body.ttl_ms == 350
    assert (cfg.battery.warn_pct, cfg.battery.dock_pct, cfg.battery.hard_pct) == (30, 25, 10)
    assert cfg.battery.dock_timeout_s == 120 and cfg.battery.dock_retries == 3
    assert cfg.battery.stale_after_s == 35.0
    assert cfg.status.port == 47192


def test_example_matches_defaults(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    p.chmod(0o600)
    assert load_config(p).model_dump() == BrainConfig().model_dump()


def test_frozen() -> None:
    cfg = BrainConfig()
    with pytest.raises(ValidationError):
        cfg.body.max_axis = 0.9  # type: ignore[misc]


@pytest.mark.parametrize(
    "section,key,good,bad",
    [
        ("body", "max_axis", ["0.01", "1.0"], ["0", "1.01", "-0.1"]),
        ("body", "max_burst_s", ["0.1", "3.0"], ["0", "3.01"]),
        ("body", "refresh_hz", ["5", "30"], ["4.9", "31"]),
        ("body", "ttl_ms", ["100", "1000"], ["99", "1001"]),
        ("battery", "dock_timeout_s", ["1", "600"], ["0", "601"]),
        ("battery", "dock_retries", ["1", "10"], ["0", "11"]),
        # two missed 10 s BATTERY reports is the least a reading may be kept
        ("battery", "stale_after_s", ["20", "300"], ["10", "19.9", "300.1"]),
        ("status", "port", ["47100", "47199"], ["47099", "47200", "80"]),
        ("bridge", "port", ["47100", "47199"], ["47099", "47200", "8000", "1024", "65535"]),
    ],
)
def test_range_edges(
    tmp_path: Path, section: str, key: str, good: list[str], bad: list[str]
) -> None:
    for value in good:
        p = _write(tmp_path, f"[{section}]\n{key} = {value}\n")
        assert load_config(p) is not None
    for value in bad:
        p = _write(tmp_path, f"[{section}]\n{key} = {value}\n")
        with pytest.raises(ConfigError) as ei:
            load_config(p)
        assert ei.value.reason == "invalid_config"


def test_battery_order_enforced(tmp_path: Path) -> None:
    for body in (
        "warn_pct = 25\n",
        "dock_pct = 10\n",
        "hard_pct = 25\n",
        "warn_pct = 20\ndock_pct = 20\n",
    ):
        with pytest.raises(ConfigError):
            load_config(_write(tmp_path, "[battery]\n" + body))


def test_ttl_must_cover_refresh(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "[body]\nrefresh_hz = 10\nttl_ms = 100\n"))


def test_bridge_host_loopback_only(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, '[bridge]\nhost = "0.0.0.0"\n'))


def test_governor_order(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "[governor]\nl1_free_mb = 400\n"))


def test_extra_key_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "[body]\nturbo = 1\n"))
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "[nonsense]\nx = 1\n"))
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "stray = 1\n"))


def test_empty_table_is_a_truncated_write_not_defaults(tmp_path: Path) -> None:
    for text in ("[battery]\n", "[status]\nport = 47192\n[battery]\n", "[body]\n\n[governor]\n"):
        with pytest.raises(ConfigError) as ei:
            load_config(_write(tmp_path, text))
        assert ei.value.reason == "invalid_config" and "empty" in str(ei.value)


def test_mode_0644_refused(tmp_path: Path) -> None:
    for mode in (0o644, 0o640, 0o660, 0o400):
        with pytest.raises(ConfigError):
            load_config(_write(tmp_path, "[status]\nport = 47192\n", mode=mode))


def test_bad_toml_and_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as ei:
        load_config(_write(tmp_path, "[body\nmax_axis = = 1\n"))
    assert ei.value.reason == "invalid_config"
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.toml")


def test_env_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BODY", '{"max_axis": 0.9}')
    monkeypatch.setenv("AIBRAIN_BODY__MAX_AXIS", "0.9")
    cfg = load_config(_write(tmp_path, "[status]\nport = 47193\n"))
    assert cfg.body.max_axis == 0.4 and cfg.status.port == 47193


def test_valid_override(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, "[body]\nmax_axis = 0.25\n[battery]\ndock_retries = 5\n"))
    assert cfg.body.max_axis == 0.25
    assert cfg.battery.dock_retries == 5


def test_paths_default_layout() -> None:
    env = {"HOME": "/home/x"}
    p = Paths.resolve(env)
    assert str(p.root) == "/home/x/Library/Application Support/Aibrain"
    assert p.config == p.root / "config" and p.state == p.root / "state"
    assert p.run == p.root / "run" and p.secrets == p.root / "secrets"
    assert str(p.logs) == "/home/x/Library/Logs/Aibrain"
    assert str(p.caches) == "/home/x/Library/Caches/Aibrain"


def test_paths_data_root_override() -> None:
    p = Paths.resolve({"HOME": "/home/x", "AIBRAIN_DATA_ROOT": "/private/tmp/ab"})
    assert str(p.root) == "/private/tmp/ab" and str(p.data) == "/private/tmp/ab/data"
    assert str(p.logs).startswith("/private/tmp/ab") and str(p.caches).startswith("/private/tmp/ab")


def test_paths_never_inside_repo() -> None:
    p = Paths.resolve({"HOME": "/home/x"})
    for d in (p.root, p.config, p.data, p.state, p.run, p.secrets, p.logs, p.caches):
        assert ROOT not in d.parents and d != ROOT


def test_paths_resolve_reads_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIBRAIN_DATA_ROOT", "/private/tmp/ab2")
    assert str(Paths.resolve().root) == "/private/tmp/ab2"


def test_socket_length() -> None:
    p = Paths.resolve({"AIBRAIN_DATA_ROOT": "/private/tmp/ab"})
    assert str(p.socket("core")) == "/private/tmp/ab/run/core.sock"
    long_root = "/private/tmp/" + "d" * 90
    with pytest.raises(ValueError):
        Paths.resolve({"AIBRAIN_DATA_ROOT": long_root}).socket("core")
    # the real default layout must fit for the names the core uses
    real = Paths.resolve({"HOME": "/home/a-longer-user-name"})
    for name in ("core", "bridge", "perception", "supervisor", "status"):
        assert len(os.fsencode(real.socket(name))) < 100
    for bad in ("", "a/b", ".hidden"):
        with pytest.raises(ValueError):
            p.socket(bad)


def test_default_config_resolves_like_toml(tmp_path: Path) -> None:
    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(tmp_path)})
    cfg = default_config(paths)
    loaded = load_config(_write(tmp_path, "[bridge]\nport = 47178\n"))
    assert cfg.bridge.stop_token_file == loaded.bridge.stop_token_file
    assert paths.resolve_file(cfg.bridge.stop_token_file) == paths.root / cfg.bridge.stop_token_file


def test_resolve_file_confinement(tmp_path: Path) -> None:
    import dataclasses

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "example-item.txt").write_text("x", encoding="utf-8")
    os.symlink(outside, root / "lnk")  # intermediate-dir symlink escaping the root
    os.symlink(outside / "example-item.txt", root / "example-final.txt")  # final-component symlink
    os.symlink(root / "sub", root / "inner")  # symlink that stays inside the root
    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(root)}, repo_root=tmp_path / "elsewhere")
    for bad in (
        "../x",
        "a/../../x",
        "/etc/hosts",
        str(outside / "example-item.txt"),
        "lnk/example-item.txt",
        "lnk/sub/example-item.txt",
        "example-final.txt",
    ):
        with pytest.raises(ValueError):
            paths.resolve_file(bad)
    assert paths.resolve_file("secrets/example-item.txt") == root / "secrets" / "example-item.txt"
    assert paths.resolve_file("inner/x") == root / "inner" / "x"  # stays inside the root
    # a root that resolves inside the repo is refused (repo_root pointing at the root itself)
    inside = dataclasses.replace(paths, repo_root=root)
    with pytest.raises(ValueError):
        inside.resolve_file("secrets/example-item.txt")


def test_data_root_inside_repo_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    with pytest.raises(ValueError):
        Paths.resolve({"AIBRAIN_DATA_ROOT": str(repo / "data")}, repo_root=repo)
    with pytest.raises(ValueError):
        Paths.resolve({"AIBRAIN_DATA_ROOT": str(repo)}, repo_root=repo)
    link = tmp_path / "link"
    os.symlink(repo / "data", link)  # symlinked root pointing into the repo
    with pytest.raises(ValueError):
        Paths.resolve({"AIBRAIN_DATA_ROOT": str(link)}, repo_root=repo)
    with pytest.raises(ValueError):
        Paths.resolve({"HOME": str(repo)}, repo_root=repo)
    other = tmp_path / "other"
    assert Paths.resolve({"AIBRAIN_DATA_ROOT": str(other)}, repo_root=repo).root == other
    # the real repo root is found from the package location
    assert (find_repo_root() or ROOT) == ROOT


def test_find_repo_root_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import aibrain.core.config as cfgmod

    monkeypatch.setattr(cfgmod, "__file__", str(tmp_path / "nowhere" / "config.py"))
    assert cfgmod.find_repo_root() is None
    paths = Paths.resolve({"AIBRAIN_DATA_ROOT": str(tmp_path / "r")})
    assert paths.repo_root is None
    assert paths.resolve_file("a/b") == tmp_path / "r" / "a" / "b"


def test_directory_and_late_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "dir"
    d.mkdir()
    with pytest.raises(ConfigError):
        load_config(d)
    good = _write(tmp_path, "[status]\nport = 47192\n")

    def boom(self: object, *a: object, **k: object) -> None:
        raise OSError("late failure")

    monkeypatch.setattr(BrainConfig, "__init__", boom)
    with pytest.raises(ConfigError) as ei:
        load_config(good)
    assert ei.value.reason == "invalid_config"


def test_relative_data_root_refused() -> None:
    for bad in ("x", "./x", "../x"):
        with pytest.raises(ValueError):
            Paths.resolve({"HOME": "/home/x", "AIBRAIN_DATA_ROOT": bad})
