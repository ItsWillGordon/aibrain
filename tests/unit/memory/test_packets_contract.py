"""The packets contract: meta.json keys, the reply.json reader, mark_answered, store policy
derived from the requester, no pruning of an in-flight OFF packet, and fullmatch ids."""

import json
import os
import stat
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
        "channel": "message",
        "who": "owner",
        "store_policy": pk.StorePolicy.ON,
    }
    base.update(kw)
    return pk.PacketContext(**base)  # type: ignore[arg-type]


# one case per Origin value: only owner-verified and allow-listed origins can keep a packet
KEEP = {Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED}


@pytest.mark.parametrize("origin", list(Origin))
@pytest.mark.parametrize("who", ["owner", "friend", "guest", "unknown", ""])
def test_store_policy_forced_off_unless_known_role_and_owner_or_allowlisted_origin(
    tmp_path: Path, origin: Origin, who: str
) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.ESCALATE, _ctx(origin=origin, who=who), now=NOW)
    keep = origin in KEEP and who in {"owner", "friend"}
    want = pk.StorePolicy.ON if keep else pk.StorePolicy.OFF
    assert packet.meta["store_policy"] == want.value
    if not keep:  # the reviewer's probe: an unknown requester's ask never survives the answer
        assert store.finish(packet) is not None and not packet.path.exists()


@pytest.mark.parametrize("origin", list(Origin))
def test_store_policy_off_request_is_never_upgraded(tmp_path: Path, origin: Origin) -> None:
    ctx = _ctx(origin=origin, store_policy=pk.StorePolicy.OFF)
    assert pk.effective_store_policy(ctx) is pk.StorePolicy.OFF


def test_unknown_message_other_probe_is_off(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(
        pk.PacketKind.ESCALATE, _ctx(origin=Origin.MESSAGE_OTHER, who="unknown"), now=NOW
    )
    assert store.finish(packet) == {"id": packet.id, "reason": "technical", "timings": {}}
    assert not packet.path.exists()


@pytest.mark.parametrize(
    ("kind", "caller"),
    [(pk.PacketKind.ESCALATE, "escalation"), (pk.PacketKind.DEEP_TASK, "brain_thread")],
)
def test_meta_carries_the_shared_contract_keys(
    tmp_path: Path, kind: pk.PacketKind, caller: str
) -> None:
    store = pk.PacketStore(tmp_path)
    ctx = _ctx(
        origin=Origin.MESSAGE_ALLOWLISTED,
        untrusted=True,
        owner_intent="target:lamp|on|true;say",
        deadline_s=600,
    )
    packet = store.build(kind, ctx, now=NOW)
    meta = json.loads((packet.path / "meta.json").read_text())
    assert meta["origin"] == "MESSAGE_ALLOWLISTED" and Origin[meta["origin"]] is ctx.origin
    assert meta["caller"] == caller and meta["expires_at"] == NOW + 600
    assert meta["answered"] is False and meta["untrusted"] is True
    assert meta["owner_intent"] == "target:lamp|on|true;say"
    assert store.read_meta(packet.id) == meta
    assert stat.S_IMODE(os.stat(packet.path / "meta.json").st_mode) == 0o600
    assert not [p for p in packet.path.iterdir() if p.name.endswith(".tmp")]


def test_mark_answered_once(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.DEEP_TASK, _ctx(), now=NOW)
    assert store.mark_answered(packet.id) is True
    assert store.mark_answered(packet.id) is False
    meta = store.read_meta(packet.id)
    assert meta is not None and meta["answered"] is True
    assert stat.S_IMODE(os.stat(packet.path / "meta.json").st_mode) == 0o600
    assert store.mark_answered("20200101T000000-deadbeef") is False  # gone
    assert store.mark_answered("../x") is False


def test_read_reply(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(pk.PacketKind.DEEP_TASK, _ctx(), now=NOW)
    assert store.read_reply(packet.id) is None  # unanswered
    (packet.path / "reply.json").write_text(json.dumps({"spoken": "It is Rayleigh scattering."}))
    assert pk.read_reply(tmp_path, packet.id) == "It is Rayleigh scattering."
    assert pk.read_reply(tmp_path, packet.id + "\n") is None
    assert pk.read_reply(tmp_path, "../" + packet.id) is None


@pytest.mark.parametrize(
    "body",
    [
        json.dumps({"spoken": 5}),
        json.dumps({"spoken": "   "}),
        json.dumps(["spoken"]),
        "{not json",
        " " * pk.REPLY_MAX_BYTES + "{}",
    ],
)
def test_read_reply_refuses_bad_bodies(tmp_path: Path, body: str) -> None:
    packet = pk.PacketStore(tmp_path).build(pk.PacketKind.DEEP_TASK, _ctx(), now=NOW)
    (packet.path / "reply.json").write_text(body)
    assert pk.read_reply(tmp_path, packet.id) is None


def test_read_reply_refuses_a_symlink(tmp_path: Path) -> None:
    packet = pk.PacketStore(tmp_path).build(pk.PacketKind.DEEP_TASK, _ctx(), now=NOW)
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"spoken": "forged"}))
    (packet.path / "reply.json").symlink_to(target)
    assert pk.read_reply(tmp_path, packet.id) is None


def test_off_packet_in_flight_is_not_pruned(tmp_path: Path) -> None:
    """V-mind-data major 5: OFF, deadline 600 s, prune at +61 s used to remove it mid-escalation."""
    store = pk.PacketStore(tmp_path)
    ctx = _ctx(store_policy=pk.StorePolicy.OFF, deadline_s=600)
    packet = store.build(pk.PacketKind.ESCALATE, ctx, now=NOW)
    assert store.prune(now=NOW + 61) == []
    assert store.prune(now=NOW + 600 + pk.OFF_MARGIN_S - 1) == []
    assert store.prune(now=NOW + 600 + pk.OFF_MARGIN_S + 1) == [packet.id]


def test_short_off_packet_still_pruned_after_60_s(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path)
    packet = store.build(
        pk.PacketKind.ESCALATE, _ctx(store_policy=pk.StorePolicy.OFF, deadline_s=5), now=NOW
    )
    assert store.prune(now=NOW + 59) == []
    assert store.prune(now=NOW + 61) == [packet.id]


def test_ids_need_a_full_match() -> None:
    assert pk.valid_packet_id("20261113T120000-deadbeef")
    assert not pk.valid_packet_id("20261113T120000-deadbeef\n")
    assert not pk.valid_packet_id("20261113T120000-deadbeefx")
