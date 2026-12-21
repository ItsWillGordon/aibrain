"""Packets (0700 dirs, 0600 files, fail-safe mode, StorePolicy, prune)."""

import json
import os
import stat
import time
from pathlib import Path

import pytest

from aibrain.core.events import Origin
from aibrain.memory import packets as pk

pytestmark = pytest.mark.unit
NOW = 1_800_000_000.0


def _ctx(**kw: object) -> pk.PacketContext:
    base: dict[str, object] = {
        "reason": "technical",
        "ask": "Why is the sky blue?",
        "origin": Origin.OWNER_VERIFIED,
        "channel": "console",
        "who": "owner",
        "store_policy": pk.StorePolicy.ON,
        "card": "core card",
    }
    base.update(kw)
    return pk.PacketContext(**base)  # type: ignore[arg-type]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_dirs_0700_files_0600_even_with_a_loose_umask(tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        store = pk.PacketStore(tmp_path / "packets")
        packet = store.build(pk.PacketKind.ESCALATE, _ctx(), now=NOW)
    finally:
        os.umask(old)
    assert _mode(store.root) == 0o700 and _mode(packet.path) == 0o700
    names = sorted(f.name for f in packet.path.iterdir())
    assert names == ["ask.md", "card.md", "context.md", "meta.json"]
    assert all(_mode(packet.path / n) == 0o600 for n in names)


def test_meta_and_files(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(ask="  x " * 400), now=NOW)
    meta = json.loads((packet.path / "meta.json").read_text())
    assert set(meta) >= {
        "id",
        "ts",
        "reason",
        "mode",
        "who",
        "person",
        "viewers",
        "allow_images",
        "trust",
        "deadline_s",
        "reply_path",
        "files",
        "origin",
        "caller",
        "expires_at",
        "answered",
        "owner_intent",
        "untrusted",
    }
    assert meta["id"] == packet.id and meta["ts"] == NOW and meta["person"] is None
    assert meta["origin"] == "OWNER_VERIFIED" and meta["caller"] == "escalation"
    assert meta["expires_at"] == NOW + 20 and meta["answered"] is False
    assert meta["owner_intent"] is None and meta["untrusted"] is False
    assert meta["reply_path"] == str(packet.path / "reply.json")
    assert len((packet.path / "ask.md").read_text()) <= pk.ASK_MAX_CHARS
    assert (packet.path / "context.md").read_text() == ""  # no context source injected
    assert meta["reply_path"].startswith(str(packet.path))


@pytest.mark.parametrize(
    ("origin", "channel", "requested", "want"),
    [
        (Origin.OWNER_VERIFIED, "console", pk.PacketMode.PRIVATE, pk.PacketMode.PRIVATE),
        (Origin.OWNER_VERIFIED, "console", pk.PacketMode.PUBLIC, pk.PacketMode.PUBLIC),
        (Origin.MESSAGE_ALLOWLISTED, "message", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.HEARD_ADDRESSED, "voice", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.OWNER_VERIFIED, "message", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.MESSAGE_OTHER, "console", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.SEEN_TEXT, "console", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.HEARD_AMBIENT, "console", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
        (Origin.SYSTEM, "console", pk.PacketMode.PRIVATE, pk.PacketMode.PUBLIC),
    ],
)
def test_mode_is_public_except_owner_console(
    origin: Origin, channel: str, requested: pk.PacketMode, want: pk.PacketMode
) -> None:
    ctx = _ctx(origin=origin, channel=channel, requested_mode=requested, asker="owner")
    assert pk.effective_mode(ctx) is want


def test_images_only_in_private_mode(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    public = store.build(
        pk.PacketKind.ESCALATE, _ctx(origin=Origin.MESSAGE_ALLOWLISTED, allow_images=True), NOW
    )
    assert public.meta["allow_images"] is False


def test_pointer_within_1_5_kb_and_prompt_has_inline_card(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    ctx = _ctx(ask="\u00e9" * 900, reason="r" * 300)
    packet = store.build(pk.PacketKind.ESCALATE, ctx, now=NOW)
    pointer = store.pointer(packet)
    assert len(pointer.encode("utf-8")) <= pk.POINTER_MAX_BYTES
    obj = json.loads(pointer)
    assert set(obj) == {
        "id",
        "ts",
        "reason",
        "mode",
        "who",
        "ask",
        "refs",
        "reply_path",
        "deadline_s",
        "trust",
    }
    assert store.prompt_text(packet) == pointer + "\n\ncore card"


def test_card_capped(tmp_path: Path) -> None:
    packet = pk.PacketStore(tmp_path).build(
        pk.PacketKind.ESCALATE, _ctx(card="word " * 2000), now=NOW
    )
    assert len((packet.path / "card.md").read_text().encode()) <= pk.CARD_MAX_TOKENS * 3


def test_store_policy_off_deletes_on_finish(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(store_policy=pk.StorePolicy.OFF), now=NOW)
    record = store.finish(packet, {"total_s": 4.2})
    assert not packet.path.exists()
    assert record == {"id": packet.id, "reason": "technical", "timings": {"total_s": 4.2}}


def test_store_policy_on_survives_finish(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(), now=NOW)
    assert store.finish(packet) is None and packet.path.is_dir()


def test_default_policy_is_off() -> None:
    ctx = pk.PacketContext(
        reason="r", ask="a", origin=Origin.SYSTEM, channel="console", who="unknown"
    )
    assert ctx.store_policy is pk.StorePolicy.OFF and pk.effective_mode(ctx) is pk.PacketMode.PUBLIC


def test_prune_after_7_days_and_off_after_60_s(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    old = store.build(pk.PacketKind.ESCALATE, _ctx(), now=NOW - pk.RETENTION_S - 1)
    recent = store.build(pk.PacketKind.ESCALATE, _ctx(), now=NOW - pk.RETENTION_S + 60)
    off_live = store.build(
        pk.PacketKind.ESCALATE, _ctx(store_policy=pk.StorePolicy.OFF), now=NOW - 10
    )
    off_stale = store.build(
        pk.PacketKind.ESCALATE, _ctx(store_policy=pk.StorePolicy.OFF), now=NOW - 61
    )
    removed = store.prune(now=NOW)
    assert sorted(removed) == sorted([old.id, off_stale.id])
    assert recent.path.is_dir() and off_live.path.is_dir()
    assert not old.path.exists() and not off_stale.path.exists()


def test_prune_treats_unreadable_meta_as_off(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(), now=time.time())
    (packet.path / "meta.json").write_text("{not json")
    assert store.prune(now=time.time()) == []  # younger than 60 s: may still be in flight
    assert store.prune(now=time.time() + 61) == [packet.id]


def test_prune_ignores_foreign_names_and_symlinks(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path / "p")
    store.build(pk.PacketKind.ESCALATE, _ctx(), now=NOW)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    (store.root / "20200101T000000-deadbeef").symlink_to(outside)
    (store.root / "notes").mkdir()
    store.prune(now=NOW + pk.RETENTION_S * 10)
    assert (outside / "keep.txt").exists() and (store.root / "notes").is_dir()


def test_bad_ids_rejected(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(store_policy=pk.StorePolicy.OFF), now=NOW)
    forged = pk.Packet(id="../../etc", path=packet.path, meta=dict(packet.meta), card="")
    with pytest.raises(pk.PacketError):
        store.finish(forged)
    assert packet.path.is_dir()


def test_module_build_uses_home_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pk, "_default_store", None)
    path = pk.build(pk.PacketKind.DEEP_TASK, _ctx())
    assert path.parent == tmp_path / ".aibrain" / "packets" and _mode(path) == 0o700


def test_ensure_packets_dir_forces_0700_even_when_it_existed(tmp_path: Path) -> None:
    root = tmp_path / "a" / "packets"
    root.mkdir(parents=True, mode=0o755)
    os.chmod(root, 0o755)  # noqa: S103  (the loose mode is the input under test)
    assert pk.ensure_packets_dir(root) == root and _mode(root) == 0o700
    fresh = pk.ensure_packets_dir(tmp_path / "b")
    assert _mode(fresh) == 0o700
