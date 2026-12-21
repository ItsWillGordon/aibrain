"""Tier-2 confirmation tickets: the single authority for actions that need a second yes.

`TicketBook.propose` decides whether a ticket may exist at all. A ticket is single use, lives 60 s
(injected clock), carries `action_hash = sha256(target_key|characteristic|value|requester|nonce)`
and a fresh one-time 4-digit code bound to the requester's message handle and that hash. The
code is stored only as an HMAC-SHA256 under a random per-ticket salt and compared in constant
time; with four digits the real guards are the three-attempt limit and the 60 s life. States:
PROPOSED -> CONFIRMED -> EXECUTED | EXPIRED | VOID | DENIED (DENIED = the owner declined).

Creation is refused (no ticket, no prompt, audit `denied`) for: the local LLM lane; any origin other
than OWNER_VERIFIED or MESSAGE_ALLOWLISTED (ambient speech, seen text, other senders, system); an
unknown or non-owner requester; a hosted-model or brain caller whose request the owner's own
parsed words do not name (the confused-deputy line); any close-only value other than the close
value in `types.CLOSE_ONLY_TARGETS` (the can't-open line; no open value exists here); public
mode (by message only with `message_in_public_mode`); more than 3 tickets in 10 minutes per
requester; the per-target cooldown. Prompts are templated by code with provenance, never model text.

Only `flow.ConfirmFlow` moves a ticket past PROPOSED and only it holds a Tier2Executor.
"""

from __future__ import annotations

import enum
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import stat
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aibrain.confirm.types import (
    ASK_DIRECTLY_LINE,
    CANT_OPEN_LINE,
    CLOSABLE,
    CLOSE_ONLY_SERVICES,
    CLOSE_ONLY_TARGETS,
    ApprovedAction,
    AuditEvent,
    AuditSink,
    Caller,
    Channel,
    Clock,
    Mode,
    Scalar,
    SetResult,
    SetStatus,
    Target,
    Tier,
    Tier2Request,
)
from aibrain.core.events import Origin

PUBLIC_LINE = "Not while we're in public."
RATE_LINE = "That's too many requests. Please try again in a few minutes."
COOLDOWN_LINE = "One moment. Please ask again shortly."

_CONFIRM_ORIGINS = frozenset({Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED})
_MODEL_CALLERS = frozenset({Caller.HOSTED_MODEL, Caller.BRAIN})
_CODE_RE = re.compile(r"\d{4}", re.ASCII)
CODE_SALT_BYTES = 16
_NAME_KEEP = re.compile(r"[^A-Za-z0-9 '\-]+", re.ASCII)
_VERB: Mapping[str, str] = {CLOSABLE: "close"}
_PROVENANCE: Mapping[Channel, str] = {
    Channel.VOICE: "by voice",
    Channel.MESSAGE: "by message",
    Channel.CONSOLE: "at the console",
    Channel.MCP: "through a model request",
}


class TicketState(enum.Enum):
    PROPOSED = "proposed"
    CONFIRMED = "confirmed"
    EXECUTED = "executed"
    EXPIRED = "expired"
    VOID = "void"
    DENIED = "denied"


OPEN_STATES = frozenset({TicketState.PROPOSED, TicketState.CONFIRMED})


@dataclass(frozen=True)
class TicketConfig:
    ttl_s: float = 60.0
    max_per_window: int = 3
    window_s: float = 600.0
    target_cooldown_s: float = 5.0
    max_wrong_codes: int = 3
    message_in_public_mode: bool = False  # default: refuse in public mode on every channel


@dataclass(frozen=True)
class Ticket:
    id: str
    target: Target
    characteristic: str
    value: Scalar
    requester_person_id: str
    handle: str
    caller: Caller
    channel: Channel
    origin: Origin
    mode_at_creation: Mode
    created: float
    expires: float
    nonce: str
    action_hash: str
    code_hash: str
    attempts: int
    state: TicketState
    result: str | None


def action_hash(
    target_key: str, characteristic: str, value: Scalar, requester: str, nonce: str
) -> str:
    """sha256(target_key|characteristic|value|requester|nonce); the value is canonical JSON."""
    raw = f"{target_key}|{characteristic}|{_value_json(value)}|{requester}|{nonce}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _code_digest(salt: bytes, ahash: str, handle: str, code: str) -> str:
    return hmac.new(salt, f"{ahash}|{handle}|{code}".encode(), hashlib.sha256).hexdigest()


def _code_hash(ahash: str, handle: str, code: str, *, salt: bytes | None = None) -> str:
    """`<salt hex>$<hmac hex>`: a fresh 16-byte salt per ticket, so equal codes never store
    equal values and nothing can be looked up in a table made beforehand."""
    salt = secrets.token_bytes(CODE_SALT_BYTES) if salt is None else salt
    return f"{salt.hex()}${_code_digest(salt, ahash, handle, code)}"


def _code_ok(stored: str, ahash: str, handle: str, code: str) -> bool:
    """Constant-time check of `code` against a stored `_code_hash` value; a malformed stored
    value matches nothing."""
    salt_hex, sep, digest = stored.partition("$")
    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    if not sep or len(salt) != CODE_SALT_BYTES:
        return False
    return hmac.compare_digest(digest, _code_digest(salt, ahash, handle, code))


def secret_code() -> str:
    """A one-time 4-digit code from the secrets module."""
    return f"{secrets.randbelow(10_000):04d}"


def _clock_hhmm(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def _value_json(value: Scalar) -> str:
    return json.dumps(value)


def _value_from_json(raw: str) -> Scalar:
    v: Any = json.loads(raw)
    if isinstance(v, bool | int | float | str):
        return v
    raise ValueError("stored value is not a scalar")


def _target_json(d: Target) -> str:
    raw = {
        "key": d.key,
        "service_type": d.service_type,
        "service_name": d.service_name,
        "alias": d.alias,
    }
    return json.dumps(raw, sort_keys=True)


def _opt_str(v: Any) -> str | None:
    return None if v is None else str(v)


def _target_from_json(raw: str) -> Target:
    r: dict[str, Any] = json.loads(raw)
    return Target(
        key=str(r["key"]),
        service_type=str(r["service_type"]),
        service_name=str(r["service_name"]),
        alias=_opt_str(r["alias"]),
    )


def target_name(target: Target) -> str:
    """The spoken name of a target: alias or service name, letters, digits and spaces only."""
    name = _NAME_KEEP.sub(" ", target.alias or target.service_name)
    name = " ".join(name.split())[:40].strip()
    if name.lower().startswith("the "):
        name = name[4:]
    return name or "target"


def action_phrase(target: Target, characteristic: str, value: Scalar) -> str:
    """Templated action text: 'close the example door', or a generic set."""
    name = target_name(target)
    if (target.service_type, characteristic) in CLOSE_ONLY_TARGETS:
        return f"{_VERB[target.service_type]} the {name}"
    shown = _NAME_KEEP.sub("", str(value))[:12]
    char = _NAME_KEEP.sub("", characteristic.replace("_", " "))[:32]
    return f"set the {name} {char} to {shown}"


def message_prompt(action: str, channel: Channel, at_hhmm: str, code: str, ttl_s: float) -> str:
    return (
        f"You asked me to {action} ({_PROVENANCE[channel]}, {at_hhmm}). "
        f"Confirm? Reply YES {code} within {int(ttl_s)} seconds."
    )


def spoken_prompt(action: str) -> str:
    return f"You asked me to {action}. Shall I?"


def is_close_value(service_type: str, characteristic: str, value: Scalar) -> bool:
    """True only for the one writable close-only value (an int, never a bool or a string)."""
    target = CLOSE_ONLY_TARGETS.get((service_type, characteristic))
    return target is not None and type(value) is int and value == target


_SELECT = (
    "SELECT id, target_json, target_key, characteristic, value_json, requester, handle, caller,"
    " channel, origin, mode, created, expires, nonce, action_hash, code_hash, attempts, state,"
    " result FROM tickets"
)
_INSERT = (
    "INSERT INTO tickets (id, target_json, target_key, characteristic, value_json, requester,"
    " handle, caller, channel, origin, mode, created, expires, nonce, action_hash, code_hash,"
    " attempts, state, result) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_SELECT_ONE = _SELECT + " WHERE id = ?"
_SELECT_ALL = _SELECT + " ORDER BY created, rowid"
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS tickets (id TEXT PRIMARY KEY, target_json TEXT NOT NULL,"
    " target_key TEXT NOT NULL, characteristic TEXT NOT NULL, value_json TEXT NOT NULL,"
    " requester TEXT NOT NULL, handle TEXT NOT NULL, caller TEXT NOT NULL, channel TEXT NOT NULL,"
    " origin TEXT NOT NULL, mode TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL,"
    " nonce TEXT NOT NULL, action_hash TEXT NOT NULL, code_hash TEXT NOT NULL,"
    " attempts INTEGER NOT NULL, state TEXT NOT NULL, result TEXT)"
)


class TicketStoreError(RuntimeError):
    """The ticket file is not a private regular file of ours (a symlink, a foreign owner, ...)."""


def _private_file_id(p: str) -> tuple[int, int]:
    """Create or open `p` without following a symlink, check it on the descriptor (no
    check-then-open) and force mode 0600. Returns (st_dev, st_ino) of the file that was opened."""
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(p, flags, 0o600)
    except OSError as exc:
        raise TicketStoreError(f"ticket store cannot be opened safely: {exc.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise TicketStoreError("ticket store must be a regular file")
        if st.st_uid != os.getuid():
            raise TicketStoreError("ticket store must belong to the current user")
        if st.st_nlink != 1:
            raise TicketStoreError("ticket store must not be hard-linked")
        os.fchmod(fd, 0o600)
        return st.st_dev, st.st_ino
    finally:
        os.close(fd)


def _open_db(path: str | Path) -> sqlite3.Connection:
    p = str(path)
    if p == ":memory:":
        conn = sqlite3.connect(p, isolation_level=None)
        conn.execute(_SCHEMA)
        return conn
    opened = _private_file_id(p)
    conn = sqlite3.connect(p, isolation_level=None)
    try:
        # sqlite opens by name, so make sure the name still points at the file checked above
        now = os.lstat(p)
        if stat.S_ISLNK(now.st_mode) or (now.st_dev, now.st_ino) != opened:
            raise TicketStoreError("ticket store was replaced while it was being opened")
        conn.execute(_SCHEMA)
    except BaseException:
        conn.close()
        raise
    return conn


class TicketBook:
    """The TicketIssuer: a sqlite-backed ticket store (path injected; file mode 0600)."""

    def __init__(
        self,
        path: str | Path,
        *,
        owners: Mapping[str, str],
        audit: AuditSink,
        clock: Clock,
        config: TicketConfig | None = None,
        code_source: Callable[[], str] = secret_code,
        fmt_time: Callable[[float], str] = _clock_hhmm,
        cooldown_for: Callable[[str, str], float | None] | None = None,
    ) -> None:
        self._owners = dict(owners)  # person_id -> allow-listed message handle
        self._handles = {h: p for p, h in self._owners.items()}
        self._audit = audit
        self._clock = clock
        self.config = config or TicketConfig()
        self._code_source = code_source
        self._fmt_time = fmt_time
        self._cooldown_for = cooldown_for
        self._db = _open_db(path)
        self.void_all("restart")  # a ticket never outlives the process that issued it

    def close(self) -> None:
        self._db.close()

    # ---- identity -------------------------------------------------------------------------------
    def is_owner(self, person_id: str | None) -> bool:
        return person_id is not None and person_id in self._owners

    def owner_for_handle(self, handle: str) -> str | None:
        return self._handles.get(handle)

    # ---- creation -------------------------------------------------------------------------------
    def propose(self, request: Tier2Request) -> SetResult:
        now = self._clock()
        self.sweep(now)
        refusal = self._refusal(request, now)
        if refusal is not None:
            reason, line = refusal
            self._emit(request, now, "denied", None, reason)
            return SetResult(SetStatus.DENIED, reason=reason, line=line)
        requester = request.requester_person_id
        if requester is None:  # pragma: no cover  (_refusal refuses a missing requester)
            return SetResult(SetStatus.DENIED, reason="requester")
        handle = self._owners[requester]
        nonce = secrets.token_hex(16)
        ahash = action_hash(
            request.target.key, request.characteristic, request.value, requester, nonce
        )
        code = self._fresh_code(handle)
        tid = "tk-" + secrets.token_hex(8)
        self._db.execute(
            _INSERT,
            (
                tid,
                _target_json(request.target),
                request.target.key,
                request.characteristic,
                _value_json(request.value),
                requester,
                handle,
                request.caller.value,
                request.channel.value,
                request.origin.value,
                request.mode.value,
                now,
                now + self.config.ttl_s,
                nonce,
                ahash,
                _code_hash(ahash, handle, code),
                0,
                TicketState.PROPOSED.value,
                None,
            ),
        )
        action = action_phrase(request.target, request.characteristic, request.value)
        prompt = message_prompt(
            action, request.channel, self._fmt_time(now), code, self.config.ttl_s
        )
        line = spoken_prompt(action) if request.channel is Channel.VOICE else None
        self._emit(request, now, "needs_confirm", tid, "ticket")
        return SetResult(
            SetStatus.NEEDS_CONFIRM, reason="confirm", ticket_id=tid, prompt=prompt, line=line
        )

    def _refusal(self, r: Tier2Request, now: float) -> tuple[str, str | None] | None:
        if r.caller is Caller.LOCAL_LLM:
            return "local_llm", ASK_DIRECTLY_LINE
        if r.origin not in _CONFIRM_ORIGINS:
            return "origin", None
        if not self.is_owner(r.requester_person_id):
            return "requester", None
        if r.caller in _MODEL_CALLERS and not r.owner_intent_matches:
            return "model_proposed", ASK_DIRECTLY_LINE
        if r.target.service_type in CLOSE_ONLY_SERVICES or (
            (r.target.service_type, r.characteristic) in CLOSE_ONLY_TARGETS
        ):
            if not is_close_value(r.target.service_type, r.characteristic, r.value):
                return "close_only", CANT_OPEN_LINE
        if r.mode is not Mode.PRIVATE and not (
            r.channel is Channel.MESSAGE and self.config.message_in_public_mode
        ):
            return "public_mode", PUBLIC_LINE
        n = self._db.execute(
            "SELECT COUNT(*) FROM tickets WHERE requester = ? AND created > ?",
            (r.requester_person_id, now - self.config.window_s),
        ).fetchone()[0]
        if int(n) >= self.config.max_per_window:
            return "rate_limit", RATE_LINE
        last = self._db.execute(
            "SELECT MAX(created) FROM tickets WHERE target_key = ?", (r.target.key,)
        ).fetchone()[0]
        cooldown = self.config.target_cooldown_s
        if self._cooldown_for is not None:
            override = self._cooldown_for(r.target.key, r.characteristic)
            if override is not None:
                cooldown = max(cooldown, override)
        if last is not None and now - float(last) < cooldown:
            return "cooldown", COOLDOWN_LINE
        return None

    def _fresh_code(self, handle: str) -> str:
        open_for_handle = self.open_tickets(handle=handle)
        for _ in range(64):
            code = self._code_source()
            if not _CODE_RE.fullmatch(code):
                raise ValueError("code source must give exactly four ASCII digits")
            if not any(self.code_matches(t, code) for t in open_for_handle):
                return code
        raise RuntimeError("no fresh confirmation code")

    # ---- reads ----------------------------------------------------------------------------------
    def get(self, ticket_id: str) -> Ticket | None:
        row = self._db.execute(_SELECT_ONE, (ticket_id,))
        got = row.fetchone()
        return None if got is None else _ticket(got)

    def all_tickets(self) -> list[Ticket]:
        rows = self._db.execute(_SELECT_ALL)
        return [_ticket(r) for r in rows.fetchall()]

    def open_tickets(
        self, *, handle: str | None = None, requester: str | None = None
    ) -> list[Ticket]:
        return [
            t
            for t in self.all_tickets()
            if t.state is TicketState.PROPOSED
            and (handle is None or t.handle == handle)
            and (requester is None or t.requester_person_id == requester)
        ]

    def code_matches(self, ticket: Ticket, code: str) -> bool:
        return _code_ok(ticket.code_hash, ticket.action_hash, ticket.handle, code)

    def hash_ok(self, ticket: Ticket) -> bool:
        """Re-check the stored action against its hash (a tampered row never executes)."""
        again = action_hash(
            ticket.target.key,
            ticket.characteristic,
            ticket.value,
            ticket.requester_person_id,
            ticket.nonce,
        )
        stored = self._db.execute(
            "SELECT target_key FROM tickets WHERE id = ?", (ticket.id,)
        ).fetchone()
        return (
            stored is not None
            and str(stored[0]) == ticket.target.key
            and hmac.compare_digest(again, ticket.action_hash)
        )

    # ---- transitions ----------------------------------------------------------------------------
    def _move(self, ticket_id: str, src: frozenset[TicketState], dst: TicketState) -> bool:
        marks = ", ".join("?" * len(src))
        cur = self._db.execute(
            f"UPDATE tickets SET state = ? WHERE id = ? AND state IN ({marks})",  # noqa: S608
            (dst.value, ticket_id, *(s.value for s in src)),
        )
        return cur.rowcount == 1

    def record_wrong_code(self, ticket_id: str, *, channel: str, mode: str) -> TicketState | None:
        """One wrong code on an open ticket; the third voids it. Returns the new state."""
        self._db.execute(
            "UPDATE tickets SET attempts = attempts + 1 WHERE id = ? AND state = ?",
            (ticket_id, TicketState.PROPOSED.value),
        )
        t = self.get(ticket_id)
        if t is None:
            return None
        if t.state is TicketState.PROPOSED and t.attempts >= self.config.max_wrong_codes:
            self.void(ticket_id, "wrong_code", channel=channel, mode=mode)
            return TicketState.VOID
        return t.state

    def confirm(self, ticket_id: str, now: float, *, channel: str, mode: str) -> Ticket | None:
        """PROPOSED -> CONFIRMED when in TTL and the hash re-checks; else nothing (or VOID)."""
        t = self.get(ticket_id)
        if t is None or t.state is not TicketState.PROPOSED:
            return None
        if now >= t.expires:
            self.sweep(now)
            return None
        if not self.hash_ok(t):
            self.void(ticket_id, "hash_mismatch", channel=channel, mode=mode)
            return None
        if not self._move(ticket_id, frozenset({TicketState.PROPOSED}), TicketState.CONFIRMED):
            return None
        self._emit_ticket(t, now, "confirmed", "approved", channel=channel, mode=mode)
        return self.get(ticket_id)

    def begin_execution(self, ticket_id: str) -> ApprovedAction | None:
        """CONFIRMED -> EXECUTED (claimed before the executor runs, so it can never run twice)."""
        t = self.get(ticket_id)
        if t is None or t.state is not TicketState.CONFIRMED or not self.hash_ok(t):
            if t is not None and t.state is TicketState.CONFIRMED:
                self.void(
                    ticket_id,
                    "hash_mismatch",
                    channel=t.channel.value,
                    mode=t.mode_at_creation.value,
                )
            return None
        if not self._move(ticket_id, frozenset({TicketState.CONFIRMED}), TicketState.EXECUTED):
            return None
        return ApprovedAction(
            ticket_id=t.id,
            target=t.target,
            characteristic=t.characteristic,
            value=t.value,
            action_hash=t.action_hash,
        )

    def record_result(self, ticket_id: str, result: SetResult, *, channel: str, mode: str) -> None:
        self._db.execute(
            "UPDATE tickets SET result = ? WHERE id = ? AND state = ?",
            (result.status.value, ticket_id, TicketState.EXECUTED.value),
        )
        t = self.get(ticket_id)
        if t is not None:
            decision = "done" if result.status is SetStatus.DONE else "failed"
            self._emit_ticket(
                t,
                self._clock(),
                decision,
                result.status.value,
                channel=channel,
                mode=mode,
                readback=result.readback,
            )

    def deny(self, ticket_id: str, *, channel: str, mode: str) -> bool:
        """PROPOSED -> DENIED: the owner declined."""
        t = self.get(ticket_id)
        if t is None or not self._move(
            ticket_id, frozenset({TicketState.PROPOSED}), TicketState.DENIED
        ):
            return False
        self._emit_ticket(t, self._clock(), "denied", "declined", channel=channel, mode=mode)
        return True

    def void(
        self, ticket_id: str, reason: str, *, channel: str | None = None, mode: str | None = None
    ) -> bool:
        t = self.get(ticket_id)
        if t is None or not self._move(ticket_id, OPEN_STATES, TicketState.VOID):
            return False
        self._emit_ticket(
            t,
            self._clock(),
            "void",
            reason,
            channel=channel or t.channel.value,
            mode=mode or t.mode_at_creation.value,
        )
        return True

    def void_all(self, reason: str) -> list[str]:
        """Stop or cancel: every open ticket becomes VOID."""
        rows = self._db.execute(
            "SELECT id FROM tickets WHERE state IN (?, ?)",
            (TicketState.PROPOSED.value, TicketState.CONFIRMED.value),
        ).fetchall()
        return [str(r[0]) for r in rows if self.void(str(r[0]), reason)]

    def sweep(self, now: float) -> list[str]:
        """Expire every open ticket whose TTL has run out (now >= expires)."""
        rows = self._db.execute(
            "SELECT id FROM tickets WHERE state IN (?, ?) AND expires <= ?",
            (TicketState.PROPOSED.value, TicketState.CONFIRMED.value, now),
        ).fetchall()
        out: list[str] = []
        for r in rows:
            tid = str(r[0])
            t = self.get(tid)
            if t is not None and self._move(tid, OPEN_STATES, TicketState.EXPIRED):
                self._emit_ticket(
                    t, now, "expired", "ttl", channel=t.channel.value, mode=t.mode_at_creation.value
                )
                out.append(tid)
        return out

    # ---- audit ----------------------------------------------------------------------------------
    def _emit(
        self, r: Tier2Request, now: float, decision: str, tid: str | None, result: str
    ) -> None:
        self._audit.append(
            AuditEvent(
                ts=now,
                actor_person=r.requester_person_id,
                channel=r.channel.value,
                mode=r.mode.value,
                alias=r.target.alias,
                target_key=r.target.key,
                char=r.characteristic,
                old_value=None,
                new_value=r.value,
                tier=int(Tier.TIER2),
                decision=decision,
                ticket_id=tid,
                model=r.caller.value if r.caller is not Caller.OWNER else None,
                source_utterance_hash=r.utterance_hash,
                result=result,
            )
        )

    def _emit_ticket(
        self,
        t: Ticket,
        now: float,
        decision: str,
        result: str,
        *,
        channel: str,
        mode: str,
        readback: Scalar | None = None,
    ) -> None:
        self._audit.append(
            AuditEvent(
                ts=now,
                actor_person=t.requester_person_id,
                channel=channel,
                mode=mode,
                alias=t.target.alias,
                target_key=t.target.key,
                char=t.characteristic,
                old_value=readback,
                new_value=t.value,
                tier=int(Tier.TIER2),
                decision=decision,
                ticket_id=t.id,
                model=t.caller.value if t.caller is not Caller.OWNER else None,
                result=result,
            )
        )


def _ticket(row: Any) -> Ticket:
    return Ticket(
        id=str(row[0]),
        target=_target_from_json(str(row[1])),
        characteristic=str(row[3]),
        value=_value_from_json(str(row[4])),
        requester_person_id=str(row[5]),
        handle=str(row[6]),
        caller=Caller(str(row[7])),
        channel=Channel(str(row[8])),
        origin=Origin(str(row[9])),
        mode_at_creation=Mode(str(row[10])),
        created=float(row[11]),
        expires=float(row[12]),
        nonce=str(row[13]),
        action_hash=str(row[14]),
        code_hash=str(row[15]),
        attempts=int(row[16]),
        state=TicketState(str(row[17])),
        result=_opt_str(row[18]),
    )
