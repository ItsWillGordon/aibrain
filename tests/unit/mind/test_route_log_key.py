"""logs/router.jsonl input_hash is keyed per install, so common messages cannot be read back."""

import hashlib
import os
import stat
from pathlib import Path

import pytest

from aibrain.mind import route_log as rl
from aibrain.mind.router import Router, RouterConfig

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "config/router.toml"


@pytest.mark.parametrize("key", [b"", b"short-key"])
def test_routelog_refuses_an_empty_or_short_key(tmp_path: Path, key: bytes) -> None:
    with pytest.raises(rl.RouteLogError):
        rl.RouteLog(tmp_path / "router.jsonl", key=key)


def test_hash_key_created_private_once_and_reused(tmp_path: Path) -> None:
    path = tmp_path / "keys" / "route-hash.key"
    old = os.umask(0o022)
    try:
        key = rl.load_hash_key(path)
    finally:
        os.umask(old)
    assert len(key) == rl.HASH_KEY_BYTES and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert rl.load_hash_key(path) == key


def test_hash_key_file_refused_when_loose_or_short_or_a_symlink(tmp_path: Path) -> None:
    loose = tmp_path / "loose.key"
    loose.write_bytes(b"k" * rl.HASH_KEY_BYTES)
    os.chmod(loose, 0o644)
    short = tmp_path / "short.key"
    short.write_bytes(b"k" * 8)
    os.chmod(short, 0o600)
    link = tmp_path / "link.key"
    link.symlink_to(short)
    for p in (loose, short, link):
        with pytest.raises((rl.RouteLogError, OSError)):
            rl.load_hash_key(p)


def test_logged_hash_is_not_the_guessable_unkeyed_hash(tmp_path: Path) -> None:
    """The reviewer's probe: "turn off the lights" logged as the plain 8-byte BLAKE2b."""
    cfg = RouterConfig.load(CFG)
    text = "turn off the lights"
    log = rl.RouteLog(tmp_path / "router.jsonl", key=rl.load_hash_key(tmp_path / "k"))
    rec = log.append(Router(cfg).route(text), text, cfg)
    plain = hashlib.blake2b(text.encode(), digest_size=8).hexdigest()
    assert rec["input_hash"] != plain
    assert rl.record(Router(cfg).route(text), text, cfg)["input_hash"] != plain  # display-only
