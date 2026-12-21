"""Escalation packets: the privacy gate between memory and a model outside the machine.

`build(kind, ctx)` is the ONLY function that turns memory or perception into text bound for the
hosted model. It writes `<root>/<id>/{meta.json, ask.md, context.md, card.md}` (root and packet dirs
0700, files 0600, every file written atomically: a private temp file, then rename).

meta.json (the contract with the local MCP server the escalated model talks to) carries, besides
the packet's own fields: `origin` (an Origin NAME), `caller` ("escalation" or "brain_thread", from
the kind), `expires_at` (epoch seconds, ts + deadline_s), `answered` (bool, set once by
`mark_answered`), `owner_intent` (string or null) and `untrusted` (bool: the turn held untrusted
content); `asker` (the core-given person id or null) and `include_sensitive` (bool) scope what the
memory tools may read and are never a model argument. The answer arrives as
`<root>/<id>/reply.json` {"spoken": str <= 280 chars}; `read_reply` is the reader.

The mode is `public` for everything except the owner's own turn that asked for private (fail
closed; the mode is frozen into meta.json and is what the MCP server enforces). `context.md` comes
from an injected source (privacy-filtered memory snippets in the private project; none here).
Store policy is derived here, never trusted from the caller: it is ON only when the caller asked
for ON AND the requester is a known role (owner, friend) AND the origin is owner-verified or
allow-listed; anything else is `StorePolicy.OFF` (unknown people store nothing). Packets are pruned
after 7 days, EXCEPT under OFF: `finish()` deletes the directory as soon as the answer is delivered
and returns only `{id, reason, timings}` for the escalation log; `prune()` deletes an OFF packet
once its deadline plus a margin has passed (at least 60 s), so an in-flight packet is never pruned.

The hosted-model worker's prompt is the pointer JSON (<= 1.5 KB) followed by the inline card
(`prompt_text`): the worker has no Read tool.
"""

from __future__ import annotations

import contextlib
import enum
import fcntl
import json
import math
import os
import re
import secrets
import shutil
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from aibrain.core.events import Origin

__all__ = [
    "ASK_MAX_CHARS",
    "CALLERS",
    "CARD_MAX_TOKENS",
    "KEEP_ORIGINS",
    "KNOWN_ROLES",
    "OFF_GRACE_S",
    "OFF_MARGIN_S",
    "OWNER_ASKER",
    "POINTER_MAX_BYTES",
    "REPLY_FILE",
    "REPLY_MAX_BYTES",
    "RETENTION_S",
    "SPOKEN_MAX",
    "ContextSource",
    "Packet",
    "PacketContext",
    "PacketError",
    "PacketKind",
    "PacketMode",
    "PacketStore",
    "StorePolicy",
    "build",
    "default_root",
    "effective_asker",
    "effective_include_sensitive",
    "effective_mode",
    "effective_store_policy",
    "ensure_packets_dir",
    "read_reply",
    "valid_packet_id",
]

ASK_MAX_CHARS = 500
CARD_MAX_TOKENS = 500
CONTEXT_MAX_TOKENS = 3000
POINTER_MAX_BYTES = 1536
RETENTION_S = 7 * 24 * 3600
OFF_GRACE_S = (
    60.0  # an OFF packet with a short deadline never outlives this, even if finish() missed
)
OFF_MARGIN_S = (
    30.0  # an OFF packet lives until deadline_s + this (finish() normally deletes it first)
)
OWNER_INTENT_MAX_CHARS = 500
REPLY_FILE = "reply.json"
REPLY_MAX_BYTES = 65536
SPOKEN_MAX = 280
_ID_RE = re.compile(r"[0-9]{8}T[0-9]{6}-[0-9a-f]{8}")  # always fullmatch: `$` takes a newline
_DIR_MODE = 0o700
_FILE_MODE = 0o600
_LOCK_FILE = ".lock"

# The roles a known person can hold. "guest" and "unknown" are not known.
KNOWN_ROLES = frozenset({"owner", "friend"})
KEEP_ORIGINS = frozenset({Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED})


class PacketError(RuntimeError):
    pass


class PacketKind(enum.Enum):
    ESCALATE = "escalate"  # a live turn handed to the hosted-model worker
    DEEP_TASK = "deep_task"  # a non-real-time task for the brain thread
    CONSOLIDATION = "consolidation"  # the nightly "sleep" job; read only by its own worker


# the MCP caller lane each kind is built for ("consolidation" is not a lane the MCP server knows,
# so it refuses a consolidation packet: that job gets no MCP tools)
CALLERS: dict[PacketKind, str] = {
    PacketKind.ESCALATE: "escalation",
    PacketKind.DEEP_TASK: "brain_thread",
    PacketKind.CONSOLIDATION: "consolidation",
}


class PacketMode(enum.Enum):
    PUBLIC = "public"
    PRIVATE = "private"


class StorePolicy(enum.Enum):
    ON = "on"
    OFF = "off"  # an unknown person present or an unknown requester: nothing survives the answer


@dataclass(frozen=True)
class PacketContext:
    reason: str
    ask: str
    origin: Origin
    channel: str
    who: str  # role id (owner, friend, guest, unknown); never a profile
    requested_mode: PacketMode = PacketMode.PUBLIC
    store_policy: StorePolicy = StorePolicy.OFF  # a request; effective_store_policy decides
    viewers: tuple[str, ...] = ()
    allow_images: bool = False
    untrusted: bool = False  # the turn held untrusted content (a fenced message, OCR, a web page)
    owner_intent: str | None = None  # the deterministic parse of the owner's own words (or None)
    deadline_s: int = 20
    card: str = ""  # the core card (<= 500 tokens), built from memory by the caller
    # The person id of who asked (the channel gate's bound id, or the verified owner), set by the
    # core, never from message text; None = unknown. The MCP memory tools read only what this
    # asker may see (meta.json `asker`; absent or malformed reads nothing).
    asker: str | None = None
    # An explicit owner request for sensitive rows; recorded only for an owner-verified PRIVATE
    # turn with an asker (the privacy issuer re-checks it).
    include_sensitive: bool = False
    # The voice wake verifier's `owner_likely` hint for this turn (a voice match, never identity).
    # The dialogue sets it only when a config switch (default off) is on and the live mode is
    # PRIVATE with no unknown present. It can make a voice packet PRIVATE (effective_mode), never
    # sensitive.
    owner_likely: bool = False


# The provider of context.md (privacy-filtered memory snippets), injected into PacketStore
ContextSource = Callable[[PacketKind, PacketContext], str]


@dataclass(frozen=True)
class Packet:
    id: str
    path: Path
    meta: dict[str, Any]
    card: str


def default_root() -> Path:
    return Path.home() / ".aibrain" / "packets"


_MOTIONS = frozenset({"dock", "undock", "turn_toward"})  # the motion intents
_INTENT_FIELD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ .-]{0,63}")


def _intent_item_ok(item: str) -> bool:
    kind, sep, rest = item.partition(":")
    if kind == "say":
        return not sep
    if kind == "motion":
        return rest in _MOTIONS
    if kind == "target":
        parts = rest.split("|")
        return len(parts) == 3 and all(_INTENT_FIELD_RE.fullmatch(p) for p in parts)
    return False


def valid_owner_intent(text: str | None) -> bool:
    """`owner_intent` in its exact meta.json format: `;`-separated items
    `target:<name>|<characteristic>|<value>`, `motion:<dock|undock|turn_toward>` or `say`,
    at most one target item, within OWNER_INTENT_MAX_CHARS."""
    if not text or len(text) > OWNER_INTENT_MAX_CHARS:
        return False
    items = text.split(";")
    if sum(i.startswith("target:") for i in items) > 1:
        return False
    return all(_intent_item_ok(i) for i in items)


def owner_intent_text(
    *,
    target: tuple[str, str, str] | None = None,
    motion: tuple[str, ...] = (),
    say: bool = False,
) -> str | None:
    """The one writer of the `owner_intent` string (from a deterministic parse of the owner's own
    words); None when there is no intent or any field falls outside the format."""
    items: list[str] = []
    if target is not None:
        items.append("target:" + "|".join(" ".join(p.split()) for p in target))
    items += [f"motion:{n}" for n in motion]
    if say:
        items.append("say")
    text = ";".join(items)
    return text if valid_owner_intent(text) else None


def valid_packet_id(packet_id: str) -> bool:
    return _ID_RE.fullmatch(packet_id) is not None


def _console_owner(ctx: PacketContext) -> bool:
    """The owner at the console with the admin password: origin OWNER_VERIFIED on the console
    channel AND the asker is the owner (the asker must agree with the origin's trust)."""
    return (
        ctx.origin is Origin.OWNER_VERIFIED
        and ctx.channel == "console"
        and effective_asker(ctx) == OWNER_ASKER
    )


def _voice_owner_likely(ctx: PacketContext) -> bool:
    """Off by default: a voice turn the dialogue flagged owner_likely
    (flag on, live PRIVATE, no unknown present), from a voice origin, asked by the gate-bound
    owner. Exactly True only; anything else is not owner_likely."""
    return (
        ctx.owner_likely is True
        and ctx.channel == "voice"
        and ctx.origin in _VOICE_ORIGINS
        and effective_asker(ctx) == OWNER_ASKER
    )


def effective_mode(ctx: PacketContext) -> PacketMode:
    """PRIVATE only for the owner's own turn that asked for it (fail closed): the console
    owner (origin OWNER_VERIFIED, channel console, asker "owner"), or a voice turn on the
    owner_likely path (`_voice_owner_likely`). Any disagreement between the asker and the origin's
    trust (a verified origin with another asker, an owner asker on an untrusted origin, no asker)
    is PUBLIC."""
    if ctx.requested_mode is not PacketMode.PRIVATE:
        return PacketMode.PUBLIC
    if _console_owner(ctx) or _voice_owner_likely(ctx):
        return PacketMode.PRIVATE
    return PacketMode.PUBLIC


_ASKER_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")  # always fullmatch (memory person ids)
# The memory service maps this asker to the owner's person id; the only asker a PRIVATE packet has
OWNER_ASKER = "owner"
_VOICE_ORIGINS = frozenset({Origin.OWNER_VERIFIED, Origin.HEARD_ADDRESSED})


def effective_asker(ctx: PacketContext) -> str | None:
    """meta.json `asker`: the core-given person id when it is a plain id, else None (unknown)."""
    a = ctx.asker
    return a if isinstance(a, str) and _ASKER_RE.fullmatch(a) else None  # pyright: ignore[reportUnnecessaryIsInstance]


def effective_include_sensitive(ctx: PacketContext, mode: PacketMode) -> bool:
    """meta.json `include_sensitive`: only the console owner's PRIVATE turn, asked; never on the
    owner_likely voice path."""
    return (
        ctx.include_sensitive is True
        and mode is PacketMode.PRIVATE
        and _console_owner(ctx)
        and ctx.owner_likely is not True
    )


def effective_store_policy(ctx: PacketContext) -> StorePolicy:
    """ON only for a known role with an owner-verified or allow-listed origin that asked for ON."""
    if ctx.store_policy is StorePolicy.ON and ctx.who in KNOWN_ROLES and ctx.origin in KEEP_ORIGINS:
        return StorePolicy.ON
    return StorePolicy.OFF


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / 3)


def _cap_tokens(text: str, limit: int) -> str:
    while _estimate_tokens(text) > limit:
        text = text[: max(0, len(text) - max(1, len(text) // 20))]
    return text


def _mkdir_private(path: Path) -> None:
    path.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
    os.chmod(path, _DIR_MODE)  # mkdir's mode is masked by the umask; this is not


def ensure_packets_dir(root: Path | None = None) -> Path:
    """Create the packets root (`default_root()` when None) and its parents as needed, and force
    it to 0700 even when it already existed (mkdir's mode is masked by the umask). Returns it."""
    path = root if root is not None else default_root()
    _mkdir_private(path)
    return path


def _write_private(path: Path, text: str) -> None:
    """Atomic 0600 write: a fresh private temp file beside `path`, then rename over it."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, _FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, _FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _read_regular(path: Path, limit: int) -> bytes | None:
    """At most `limit` bytes of a regular, non-symlinked file; None for anything else."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            return None
        data = fh.read(limit + 1)
    return None if len(data) > limit else data


def read_reply(root: Path, packet_id: str) -> str | None:
    """`<root>/<packet_id>/reply.json`'s `spoken` (the MCP submit_answer record), or None while
    unanswered or when the file is not a regular file of at most 64 KB holding a JSON object whose
    `spoken` is a non-blank string. The id is checked before any path is made."""
    if not valid_packet_id(packet_id):
        return None
    raw = _read_regular(root / packet_id / REPLY_FILE, REPLY_MAX_BYTES - 1)
    if raw is None:
        return None
    try:
        obj: object = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    spoken = cast(dict[str, Any], obj).get("spoken")
    return spoken if isinstance(spoken, str) and spoken.strip() else None


class PacketStore:
    """The packet directory owner (build, read, mark answered, finish, prune)."""

    def __init__(
        self, root: Path | None = None, context_source: ContextSource | None = None
    ) -> None:
        self.root = root if root is not None else default_root()
        self.context_source = context_source

    def _context(self, kind: PacketKind, ctx: PacketContext) -> str:
        """context.md text from the injected source (privacy-filtered memory); "" when there
        is none, it fails or it returns a non-string (fail closed: no memory, never an error)."""
        if self.context_source is None:
            return ""
        try:
            text = self.context_source(kind, ctx)
        except Exception:
            return ""
        return text if isinstance(text, str) else ""  # pyright: ignore[reportUnnecessaryIsInstance]

    def _dir(self, packet_id: str) -> Path:
        if not valid_packet_id(packet_id):
            raise PacketError("bad packet id")
        return self.root / packet_id

    def build(self, kind: PacketKind, ctx: PacketContext, now: float | None = None) -> Packet:
        ts = time.time() if now is None else now
        stamp = datetime.fromtimestamp(ts, UTC).strftime("%Y%m%dT%H%M%S")
        packet_id = f"{stamp}-{secrets.token_hex(4)}"
        _mkdir_private(self.root)
        path = self._dir(packet_id)
        path.mkdir(mode=_DIR_MODE)
        os.chmod(path, _DIR_MODE)
        mode = effective_mode(ctx)
        policy = effective_store_policy(ctx)
        ask = " ".join(ctx.ask.split())[:ASK_MAX_CHARS]
        card = _cap_tokens(ctx.card.strip(), CARD_MAX_TOKENS)
        context = self._context(kind, ctx)  # privacy-filtered memory, <= CONTEXT_MAX_TOKENS
        files = ["ask.md", "context.md", "card.md"]
        deadline_s = max(1, int(ctx.deadline_s))
        # The exact format or nothing (never a truncated item): the MCP reader fails closed anyway.
        intent = ctx.owner_intent if valid_owner_intent(ctx.owner_intent) else None
        meta: dict[str, Any] = {
            "id": packet_id,
            "ts": ts,
            "kind": kind.value,
            "caller": CALLERS[kind],
            "reason": ctx.reason[:80],
            "mode": mode.value,
            "who": ctx.who[:24],
            "person": None,  # filled by the identity layer; unknown here
            "asker": effective_asker(ctx),  # the MCP memory tools' caller identity
            "include_sensitive": effective_include_sensitive(ctx, mode),
            "viewers": list(ctx.viewers),
            "allow_images": bool(ctx.allow_images and mode is PacketMode.PRIVATE),
            "origin": ctx.origin.name,
            "trust": ctx.origin.name,  # the pointer's provenance field: the same Origin, never text
            "untrusted": bool(ctx.untrusted),
            "owner_intent": intent,
            "deadline_s": deadline_s,
            "expires_at": ts + deadline_s,
            "answered": False,
            "reply_path": str(path / REPLY_FILE),
            "store_policy": policy.value,
            "files": files,
        }
        _write_private(path / "ask.md", ask)
        _write_private(path / "context.md", _cap_tokens(context, CONTEXT_MAX_TOKENS))
        _write_private(path / "card.md", card)
        _write_private(path / "meta.json", json.dumps(meta, sort_keys=True, indent=1))
        return Packet(id=packet_id, path=path, meta=meta, card=card)

    def read_meta(self, packet_id: str) -> dict[str, Any] | None:
        """meta.json of a packet, or None (bad id, gone, unreadable, not a JSON object)."""
        if not valid_packet_id(packet_id):
            return None
        raw = _read_regular(self.root / packet_id / "meta.json", REPLY_MAX_BYTES)
        if raw is None:
            return None
        try:
            obj: object = json.loads(raw.decode("utf-8"))
        except ValueError:
            return None
        return cast(dict[str, Any], obj) if isinstance(obj, dict) else None

    def mark_answered(self, packet_id: str) -> bool:
        """Atomically set meta `answered` (an flock on the packet's lock file, then an atomic
        rewrite); False when it already was, or the packet is gone or unreadable."""
        if not valid_packet_id(packet_id):
            return False
        path = self.root / packet_id
        try:
            fd = os.open(path / _LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, _FILE_MODE)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            meta = self.read_meta(packet_id)
            if meta is None or meta.get("answered") is not False:
                return False
            meta["answered"] = True
            try:
                _write_private(path / "meta.json", json.dumps(meta, sort_keys=True, indent=1))
            except OSError:
                return False
            return True
        finally:
            os.close(fd)  # closing releases the flock

    def read_reply(self, packet_id: str) -> str | None:
        return read_reply(self.root, packet_id)

    def pointer(self, packet: Packet) -> str:
        """The pointer JSON handed to the escalated model (<= 1.5 KB)."""
        m = packet.meta
        obj = {
            "id": m["id"],
            "ts": m["ts"],
            "reason": m["reason"],
            "mode": m["mode"],
            "who": m["who"],
            "ask": (packet.path / "ask.md").read_text(encoding="utf-8"),
            "refs": list(cast("list[str]", m["files"])),
            "reply_path": m["reply_path"],
            "deadline_s": m["deadline_s"],
            "trust": m["trust"],
        }
        text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        while len(text.encode("utf-8")) > POINTER_MAX_BYTES and obj["ask"]:
            obj["ask"] = str(obj["ask"])[:-20]
            text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if len(text.encode("utf-8")) > POINTER_MAX_BYTES:
            raise PacketError("pointer over 1.5 KB")
        return text

    def prompt_text(self, packet: Packet) -> str:
        """What the hosted-model worker receives: pointer JSON, then the inline card."""
        return self.pointer(packet) + "\n\n" + packet.card

    def finish(
        self, packet: Packet, timings: dict[str, float] | None = None
    ) -> dict[str, Any] | None:
        """Answer delivered (or the task ended). StorePolicy OFF: delete now, return the
        escalation-log record."""
        if packet.meta.get("store_policy") != StorePolicy.OFF.value:
            return None
        self._remove(self._dir(packet.id))
        reason = packet.meta.get("reason", "")
        return {"id": packet.id, "reason": reason, "timings": dict(timings or {})}

    def _remove(self, path: Path) -> None:
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)

    def prune(self, now: float | None = None) -> list[str]:
        """Delete packets older than 7 days, every StorePolicy OFF packet past its deadline plus a
        margin (at least 60 s), and unreadable ones (aged by the directory, 60 s)."""
        if not self.root.is_dir():
            return []
        t = time.time() if now is None else now
        removed: list[str] = []
        for entry in sorted(self.root.iterdir()):
            if not valid_packet_id(entry.name) or entry.is_symlink() or not entry.is_dir():
                continue
            ts: float | None = None
            policy = StorePolicy.OFF.value
            off_limit = OFF_GRACE_S
            with contextlib.suppress(OSError, ValueError, TypeError, AttributeError, KeyError):
                meta = cast("dict[str, Any]", json.loads((entry / "meta.json").read_text("utf-8")))
                ts = float(meta["ts"])
                policy = str(meta.get("store_policy", StorePolicy.OFF.value))
                off_limit = max(OFF_GRACE_S, float(meta.get("deadline_s", 0)) + OFF_MARGIN_S)
            if ts is None:  # unreadable or half-written: fail-safe as OFF, aged by the directory
                with contextlib.suppress(OSError):
                    ts = entry.stat().st_mtime
            age = t - ts if ts is not None else math.inf
            limit = off_limit if policy != StorePolicy.ON.value else RETENTION_S
            if age > limit:
                self._remove(entry)
                removed.append(entry.name)
        return removed


_default_store: PacketStore | None = None


def build(kind: PacketKind, ctx: PacketContext) -> Path:
    """`build(kind, ctx) -> Path` on the default store (~/.aibrain/packets)."""
    global _default_store
    if _default_store is None:
        _default_store = PacketStore()
    return _default_store.build(kind, ctx).path
