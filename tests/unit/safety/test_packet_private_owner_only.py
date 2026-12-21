"""An escalation packet is PRIVATE only for the owner's own turn, and the asker must agree with
the origin's trust (fail closed). Over every origin, channel, asker, requested mode, owner_likely
hint and sensitive request, through the real packets.build and the meta.json it wrote (what the
MCP server reads):
- PRIVATE exactly when PRIVATE was requested, the asker is the owner ("owner") and either the
  turn is the console with the admin password (origin OWNER_VERIFIED, channel console) or a voice
  turn with the owner_likely hint (exactly True) from a voice origin (OWNER_VERIFIED or
  HEARD_ADDRESSED); everything else, including any asker/origin mismatch, is PUBLIC;
- include_sensitive exactly when it was requested on a PRIVATE console-owner packet without the
  owner_likely hint: a voice match never reaches sensitive rows.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from aibrain.core.events import Origin
from aibrain.memory import packets as pk

pytestmark = [pytest.mark.unit]

NOW = 1_800_000_000.0
CHANNELS = ("console", "voice", "message")
ASKERS = ("owner", "person-a", "person-b", None, "bad id")
HINTS: tuple[object, ...] = (False, True, 1)
VOICE_ORIGINS = {Origin.OWNER_VERIFIED, Origin.HEARD_ADDRESSED}


def expected(
    origin: Origin, channel: str, asker: str | None, requested: pk.PacketMode, hint: object
) -> tuple[str, bool]:
    """(mode, sensitive-allowed) from the invariant in the module docstring."""
    if requested is not pk.PacketMode.PRIVATE or asker != "owner":
        return "public", False
    console = origin is Origin.OWNER_VERIFIED and channel == "console"
    voice = hint is True and channel == "voice" and origin in VOICE_ORIGINS
    if console:
        return "private", hint is not True
    return ("private" if voice else "public"), False


def test_private_only_for_the_owner_and_sensitive_only_at_the_console(tmp_path: Path) -> None:
    store = pk.PacketStore(tmp_path / "packets")
    privates = sensitives = 0
    for origin, channel, asker, requested, hint, asked in itertools.product(
        Origin, CHANNELS, ASKERS, pk.PacketMode, HINTS, (False, True)
    ):
        ctx = pk.PacketContext(
            reason="r", ask="q", origin=origin, channel=channel, who="owner",
            requested_mode=requested, asker=asker, include_sensitive=asked,
            owner_likely=hint,  # type: ignore[arg-type]  (a damaged value must fail closed)
        )  # fmt: skip
        built = store.build(pk.PacketKind.ESCALATE, ctx, now=NOW)
        mode, sens_ok = expected(origin, channel, asker, requested, hint)
        case = (origin.name, channel, asker, requested.value, hint, asked)
        assert built.meta["mode"] == mode, case
        assert built.meta["include_sensitive"] is (asked and sens_ok), case
        on_disk = store.read_meta(built.id)
        assert on_disk is not None and on_disk["mode"] == mode, case
        assert on_disk["include_sensitive"] is (asked and sens_ok), case
        privates += mode == "private"
        sensitives += bool(asked and sens_ok)
    assert privates and sensitives  # not vacuous: the owner's paths do open
