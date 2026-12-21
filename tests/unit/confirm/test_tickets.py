"""TicketBook creation rules, refusal table, state transitions, TTL, hash and storage."""

from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from aibrain.confirm import types as T
from aibrain.confirm.tickets import (
    COOLDOWN_LINE,
    PUBLIC_LINE,
    RATE_LINE,
    TicketBook,
    TicketConfig,
    TicketState,
    action_hash,
    action_phrase,
    secret_code,
)
from aibrain.core.events import Origin

pytestmark = pytest.mark.unit

OWNER = "principal-a"
OWNER_B = "principal-b"
OWNERS = {OWNER: "principal-a@example.com", OWNER_B: "principal-b@example.com"}


def dev(key: str, service: str, alias: str | None) -> T.Target:
    return T.Target(
        key=key,
        service_type=service,
        service_name=f"example {service}",
        alias=alias,
    )


DOOR_A = dev("example-door-1", T.CLOSABLE, "example door")
DOOR_B = dev("example-door-2", T.CLOSABLE, "second example door")
DOOR_C = dev("example-door-3", T.CLOSABLE, "third example door")
DIAL = dev("example-dial-1", "dial", "example dial")
TARGET = {DOOR_A: "target_state", DOOR_B: "target_state", DOOR_C: "target_state"}


class Clock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Codes:
    def __init__(self, *codes: str) -> None:
        self.codes = list(codes)
        self.n = 0

    def __call__(self) -> str:
        if self.codes:
            return self.codes.pop(0)
        self.n += 1
        return f"{1000 + self.n:04d}"


def req(
    target: T.Target = DOOR_A,
    char: str | None = None,
    value: T.Scalar | None = None,
    *,
    requester: str | None = OWNER,
    caller: T.Caller = T.Caller.OWNER,
    channel: T.Channel = T.Channel.VOICE,
    origin: Origin = Origin.OWNER_VERIFIED,
    mode: T.Mode = T.Mode.PRIVATE,
    match: bool = False,
) -> T.Tier2Request:
    c = char if char is not None else TARGET.get(target, "target_level")
    v: T.Scalar = (
        value if value is not None else T.CLOSE_ONLY_TARGETS.get((target.service_type, c), 40)
    )
    return T.Tier2Request(
        target=target,
        characteristic=c,
        value=v,
        requester_person_id=requester,
        caller=caller,
        channel=channel,
        origin=origin,
        mode=mode,
        owner_intent_matches=match,
    )


class Rig:
    def __init__(self, path: str | Path = ":memory:", **cfg: object) -> None:
        self.clock = Clock()
        self.audit: list[T.AuditEvent] = []
        self.codes = Codes("4827")
        self.book = TicketBook(
            path,
            owners=OWNERS,
            audit=self,
            clock=self.clock,
            config=TicketConfig(**cfg),  # type: ignore[arg-type]
            code_source=self.codes,
            fmt_time=lambda _ts: "14:05",
        )

    def append(self, event: T.AuditEvent) -> None:
        self.audit.append(event)

    def decisions(self) -> list[str]:
        return [e.decision for e in self.audit]


@pytest.fixture
def rig() -> Iterator[Rig]:
    r = Rig()
    yield r
    r.book.close()


# ---- creation and prompts ---------------------------------------------------------------------


def test_voice_request_gets_templated_prompts_with_provenance(rig: Rig) -> None:
    out = rig.book.propose(req())
    assert out.status is T.SetStatus.NEEDS_CONFIRM
    assert out.prompt == (
        "You asked me to close the example door (by voice, 14:05). "
        "Confirm? Reply YES 4827 within 60 seconds."
    )
    assert out.line == "You asked me to close the example door. Shall I?"
    t = rig.book.get(out.ticket_id or "")
    assert t is not None
    assert t.state is TicketState.PROPOSED
    assert t.expires - t.created == 60.0
    assert t.handle == OWNERS[OWNER]
    assert rig.decisions() == ["needs_confirm"]
    assert rig.book.code_matches(t, "4827")
    assert not rig.book.code_matches(t, "4828")


def test_message_request_prompt_and_no_spoken_line(rig: Rig) -> None:
    out = rig.book.propose(
        req(DOOR_B, channel=T.Channel.MESSAGE, origin=Origin.MESSAGE_ALLOWLISTED)
    )
    assert out.status is T.SetStatus.NEEDS_CONFIRM
    assert out.prompt is not None and out.prompt.startswith(
        "You asked me to close the second example door (by message, 14:05)."
    )
    assert out.line is None


@pytest.mark.parametrize(
    ("target", "phrase"),
    [
        (DOOR_A, "close the example door"),
        (DOOR_B, "close the second example door"),
        (DOOR_C, "close the third example door"),
        (DIAL, "set the example dial target level to 40"),
        (dev("k-x", T.CLOSABLE, "The <b>Other</b> Door!!"), "close the b Other b Door"),
        (dev("k-y", T.CLOSABLE, None), "close the example closable"),
    ],
)
def test_action_phrase_is_code_templated(target: T.Target, phrase: str) -> None:
    char = TARGET.get(target, "target_level" if target is DIAL else "target_state")
    value = T.CLOSE_ONLY_TARGETS.get((target.service_type, char), 40)
    assert action_phrase(target, char, value) == phrase


def test_model_caller_with_owner_intent_gets_a_ticket(rig: Rig) -> None:
    for caller, target in ((T.Caller.HOSTED_MODEL, DOOR_A), (T.Caller.BRAIN, DOOR_B)):
        out = rig.book.propose(req(target, caller=caller, channel=T.Channel.MCP, match=True))
        assert out.status is T.SetStatus.NEEDS_CONFIRM
        t = rig.book.get(out.ticket_id or "")
        assert t is not None and t.caller is caller
        assert out.prompt is not None and "(through a model request, 14:05)" in out.prompt


def test_other_tier2_any_value_allowed(rig: Rig) -> None:
    assert rig.book.propose(req(DIAL, value=55)).status is T.SetStatus.NEEDS_CONFIRM


# ---- refusal table ----------------------------------------------------------------------------


def _assert_refused(rig: Rig, out: T.SetResult, reason: str, line: str | None) -> None:
    assert out.status is T.SetStatus.DENIED
    assert out.reason == reason
    assert out.line == line
    assert out.ticket_id is None and out.prompt is None
    assert rig.book.all_tickets() == []
    assert rig.decisions()[-1] == "denied"
    assert rig.audit[-1].result == reason


@pytest.mark.parametrize(
    "origin", [o for o in Origin if o not in (Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED)]
)
@pytest.mark.parametrize("caller", [T.Caller.OWNER, T.Caller.HOSTED_MODEL, T.Caller.RULE])
def test_untrusted_origins_never_create_a_ticket(
    rig: Rig, origin: Origin, caller: T.Caller
) -> None:
    out = rig.book.propose(req(origin=origin, caller=caller, match=True))
    _assert_refused(rig, out, "origin", None)


@pytest.mark.parametrize("requester", [None, "example-guest", ""])
def test_unknown_or_non_owner_requester_refused(rig: Rig, requester: str | None) -> None:
    _assert_refused(rig, rig.book.propose(req(requester=requester)), "requester", None)


@pytest.mark.parametrize("match", [True, False])
def test_local_llm_lane_never_gets_a_ticket(rig: Rig, match: bool) -> None:
    out = rig.book.propose(req(caller=T.Caller.LOCAL_LLM, match=match))
    _assert_refused(rig, out, "local_llm", T.ASK_DIRECTLY_LINE)


@pytest.mark.parametrize("caller", [T.Caller.HOSTED_MODEL, T.Caller.BRAIN])
def test_model_proposed_action_gets_the_confused_deputy_line(rig: Rig, caller: T.Caller) -> None:
    out = rig.book.propose(req(caller=caller, channel=T.Channel.MCP, match=False))
    _assert_refused(rig, out, "model_proposed", T.ASK_DIRECTLY_LINE)


_NOT_CLOSE: list[T.Scalar] = [0, 2, 3, -1, 100, True, False, "1", "0", 1.0, 0.0]


@pytest.mark.parametrize("target", [DOOR_A, DOOR_B, DOOR_C])
@pytest.mark.parametrize("value", _NOT_CLOSE)
def test_close_only_class_accepts_only_the_close_value(
    rig: Rig, target: T.Target, value: T.Scalar
) -> None:
    close = T.CLOSE_ONLY_TARGETS[(target.service_type, TARGET[target])]
    if type(value) is int and value == close:
        pytest.skip("the close value itself")
    out = rig.book.propose(req(target, value=value, match=True))
    _assert_refused(rig, out, "close_only", T.CANT_OPEN_LINE)


@pytest.mark.parametrize("target", [DOOR_A, DOOR_B, DOOR_C])
def test_close_only_class_other_characteristic_refused(rig: Rig, target: T.Target) -> None:
    out = rig.book.propose(req(target, char="Name", value=1))
    _assert_refused(rig, out, "close_only", T.CANT_OPEN_LINE)


@pytest.mark.parametrize("channel", list(T.Channel))
def test_public_mode_refused_on_every_channel_by_default(rig: Rig, channel: T.Channel) -> None:
    out = rig.book.propose(req(channel=channel, mode=T.Mode.PUBLIC))
    _assert_refused(rig, out, "public_mode", PUBLIC_LINE)


def test_public_message_only_with_the_flag() -> None:
    r = Rig(message_in_public_mode=True)
    ok = r.book.propose(
        req(channel=T.Channel.MESSAGE, origin=Origin.MESSAGE_ALLOWLISTED, mode=T.Mode.PUBLIC)
    )
    assert ok.status is T.SetStatus.NEEDS_CONFIRM
    r.clock.now += 10
    out = r.book.propose(req(DOOR_B, channel=T.Channel.VOICE, mode=T.Mode.PUBLIC))
    assert out.status is T.SetStatus.DENIED and out.reason == "public_mode"


def test_rate_limit_three_per_ten_minutes_per_requester(rig: Rig) -> None:
    for d in (DOOR_A, DOOR_B, DOOR_C):
        assert rig.book.propose(req(d)).status is T.SetStatus.NEEDS_CONFIRM
        rig.clock.now += 10
    out = rig.book.propose(req(DIAL))
    assert (out.status, out.reason, out.line) == (T.SetStatus.DENIED, "rate_limit", RATE_LINE)
    assert len(rig.book.all_tickets()) == 3
    # the other principal has their own budget
    assert rig.book.propose(req(DIAL, requester=OWNER_B)).status is T.SetStatus.NEEDS_CONFIRM
    rig.clock.now = 1_000.0 + 600.0  # the first ticket leaves the window
    assert rig.book.propose(req(DOOR_A)).status is T.SetStatus.NEEDS_CONFIRM


def test_per_target_cooldown(rig: Rig) -> None:
    assert rig.book.propose(req(DOOR_A)).status is T.SetStatus.NEEDS_CONFIRM
    rig.clock.now += 4.9
    out = rig.book.propose(req(DOOR_A, requester=OWNER_B))
    assert (out.reason, out.line) == ("cooldown", COOLDOWN_LINE)
    rig.clock.now += 0.1
    assert rig.book.propose(req(DOOR_A, requester=OWNER_B)).status is T.SetStatus.NEEDS_CONFIRM


def test_cooldown_override_from_the_rule() -> None:
    r = Rig()
    r.book._cooldown_for = lambda key, _c: 30.0 if key == DOOR_A.key else None  # pyright: ignore[reportPrivateUsage]
    assert r.book.propose(req(DOOR_A)).status is T.SetStatus.NEEDS_CONFIRM
    r.clock.now += 20
    assert r.book.propose(req(DOOR_A)).reason == "cooldown"
    assert r.book.propose(req(DOOR_B)).status is T.SetStatus.NEEDS_CONFIRM


# ---- state transitions ------------------------------------------------------------------------


def _ticket(rig: Rig, target: T.Target = DOOR_A) -> str:
    out = rig.book.propose(req(target))
    assert out.ticket_id is not None
    return out.ticket_id


def _state(rig: Rig, tid: str) -> TicketState:
    t = rig.book.get(tid)
    assert t is not None
    return t.state


KW = {"channel": "voice", "mode": "private"}


def test_proposed_confirmed_executed_single_use(rig: Rig) -> None:
    tid = _ticket(rig)
    assert rig.book.confirm(tid, rig.clock.now, **KW) is not None
    assert _state(rig, tid) is TicketState.CONFIRMED
    assert rig.book.confirm(tid, rig.clock.now, **KW) is None
    action = rig.book.begin_execution(tid)
    assert action is not None
    assert (action.ticket_id, action.target, action.characteristic, action.value) == (
        tid,
        DOOR_A,
        "target_state",
        1,
    )
    assert _state(rig, tid) is TicketState.EXECUTED
    assert rig.book.begin_execution(tid) is None
    rig.book.record_result(tid, T.SetResult(T.SetStatus.DONE, readback=1), **KW)
    assert rig.book.get(tid).result == "done"  # type: ignore[union-attr]
    assert rig.decisions() == ["needs_confirm", "confirmed", "done"]


def test_begin_execution_needs_confirmed(rig: Rig) -> None:
    tid = _ticket(rig)
    assert rig.book.begin_execution(tid) is None
    assert _state(rig, tid) is TicketState.PROPOSED


def test_proposed_expires_at_60s(rig: Rig) -> None:
    tid = _ticket(rig)
    assert rig.book.sweep(rig.clock.now + 59.0) == []
    assert _state(rig, tid) is TicketState.PROPOSED
    assert rig.book.sweep(rig.clock.now + 60.0) == [tid]
    assert _state(rig, tid) is TicketState.EXPIRED
    assert rig.decisions()[-1] == "expired"
    assert rig.book.confirm(tid, rig.clock.now, **KW) is None


@pytest.mark.parametrize(("dt", "ok"), [(59.0, True), (59.999, True), (60.0, False), (61.0, False)])
def test_confirm_respects_ttl(rig: Rig, dt: float, ok: bool) -> None:
    tid = _ticket(rig)
    got = rig.book.confirm(tid, rig.clock.now + dt, **KW)
    assert (got is not None) is ok
    assert _state(rig, tid) is (TicketState.CONFIRMED if ok else TicketState.EXPIRED)


def test_confirmed_expires_too(rig: Rig) -> None:
    tid = _ticket(rig)
    rig.book.confirm(tid, rig.clock.now, **KW)
    rig.book.sweep(rig.clock.now + 60)
    assert _state(rig, tid) is TicketState.EXPIRED
    assert rig.book.begin_execution(tid) is None


def test_proposed_and_confirmed_void_on_stop(rig: Rig) -> None:
    a = _ticket(rig, DOOR_A)
    rig.clock.now += 1
    b = _ticket(rig, DOOR_B)
    rig.book.confirm(b, rig.clock.now, **KW)
    assert sorted(rig.book.void_all("stop")) == sorted([a, b])
    assert _state(rig, a) is TicketState.VOID and _state(rig, b) is TicketState.VOID
    assert rig.book.begin_execution(b) is None
    assert rig.book.void_all("stop") == []


def test_proposed_denied_when_owner_declines(rig: Rig) -> None:
    tid = _ticket(rig)
    assert rig.book.deny(tid, **KW)
    assert _state(rig, tid) is TicketState.DENIED
    assert rig.book.confirm(tid, rig.clock.now, **KW) is None


@pytest.mark.parametrize("terminal", ["executed", "expired", "void", "denied"])
def test_terminal_states_never_move(rig: Rig, terminal: str) -> None:
    tid = _ticket(rig)
    if terminal == "executed":
        rig.book.confirm(tid, rig.clock.now, **KW)
        rig.book.begin_execution(tid)
    elif terminal == "expired":
        rig.book.sweep(rig.clock.now + 60)
    elif terminal == "void":
        rig.book.void(tid, "cancel")
    else:
        rig.book.deny(tid, **KW)
    before = _state(rig, tid)
    assert before.value == terminal
    assert rig.book.confirm(tid, rig.clock.now, **KW) is None
    assert rig.book.begin_execution(tid) is None
    assert not rig.book.deny(tid, **KW)
    assert not rig.book.void(tid, "cancel")
    assert rig.book.sweep(rig.clock.now + 1_000) == []
    assert rig.book.record_wrong_code(tid, **KW) is before
    assert _state(rig, tid) is before


def test_unknown_ticket_ids(rig: Rig) -> None:
    assert rig.book.get("tk-none") is None
    assert rig.book.confirm("tk-none", 0.0, **KW) is None
    assert rig.book.begin_execution("tk-none") is None
    assert rig.book.record_wrong_code("tk-none", **KW) is None
    assert not rig.book.deny("tk-none", **KW)


def test_three_wrong_codes_void(rig: Rig) -> None:
    tid = _ticket(rig)
    assert rig.book.record_wrong_code(tid, **KW) is TicketState.PROPOSED
    assert rig.book.record_wrong_code(tid, **KW) is TicketState.PROPOSED
    assert rig.book.record_wrong_code(tid, **KW) is TicketState.VOID
    assert rig.audit[-1].decision == "void" and rig.audit[-1].result == "wrong_code"


# ---- hash, codes and storage ------------------------------------------------------------------


def test_action_hash_formula() -> None:
    raw = "example-door-1|target_state|1|principal-a|abc"
    assert action_hash("example-door-1", "target_state", 1, OWNER, "abc") == (
        hashlib.sha256(raw.encode()).hexdigest()
    )
    assert action_hash("example-door-1", "target_state", 1, OWNER, "abc") != action_hash(
        "example-door-1", "target_state", True, OWNER, "abc"
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("value_json", json.dumps(0)),
        ("characteristic", "Name"),
        ("requester", OWNER_B),
        ("nonce", "example-nonce"),
        ("target_key", "k-other"),
    ],
)
def test_tampered_row_never_confirms(rig: Rig, column: str, value: str) -> None:
    tid = _ticket(rig)
    rig.book._db.execute(  # pyright: ignore[reportPrivateUsage]
        f"UPDATE tickets SET {column} = ? WHERE id = ?",  # noqa: S608
        (value, tid),
    )
    assert rig.book.confirm(tid, rig.clock.now, **KW) is None
    assert _state(rig, tid) is TicketState.VOID
    assert rig.audit[-1].result == "hash_mismatch"


def test_tamper_between_confirm_and_execution(rig: Rig) -> None:
    tid = _ticket(rig)
    rig.book.confirm(tid, rig.clock.now, **KW)
    rig.book._db.execute(  # pyright: ignore[reportPrivateUsage]
        "UPDATE tickets SET value_json = ? WHERE id = ?", (json.dumps(0), tid)
    )
    assert rig.book.begin_execution(tid) is None
    assert _state(rig, tid) is TicketState.VOID


def test_codes_are_fresh_per_handle() -> None:
    r = Rig()
    r.codes.codes = ["1111", "1111", "1111", "2222"]
    a = r.book.propose(req(DOOR_A))
    r.clock.now += 10
    b = r.book.propose(req(DOOR_B))
    assert a.prompt is not None and "YES 1111" in a.prompt
    assert b.prompt is not None and "YES 2222" in b.prompt


@pytest.mark.parametrize("bad", ["123", "12345", "abcd", "١٢٣٤", " 123"])
def test_code_source_must_give_four_ascii_digits(bad: str) -> None:
    r = Rig()
    r.codes.codes = [bad]
    with pytest.raises(ValueError):
        r.book.propose(req())


def test_same_code_forever_is_refused() -> None:
    r = Rig()
    r.book._code_source = lambda: "1111"  # pyright: ignore[reportPrivateUsage]
    r.book.propose(req(DOOR_A))
    r.clock.now += 10
    with pytest.raises(RuntimeError):
        r.book.propose(req(DOOR_B))


def test_secret_code_shape() -> None:
    for _ in range(200):
        c = secret_code()
        assert len(c) == 4 and c.isascii() and c.isdigit()


def test_db_file_is_0600_and_restart_voids_open_tickets(tmp_path: Path) -> None:
    path = tmp_path / "tickets.db"
    r = Rig(path)
    tid = _ticket(r)
    r.clock.now += 10
    done = _ticket(r, DOOR_B)
    r.book.confirm(done, r.clock.now, **KW)
    r.book.begin_execution(done)
    r.book.close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    r2 = Rig(path)
    assert _state(r2, tid) is TicketState.VOID
    assert _state(r2, done) is TicketState.EXECUTED
    t = r2.book.get(done)
    assert t is not None and t.target == DOOR_B and t.value == 1
    assert r2.audit[-1].result == "restart"
    r2.book.close()


def test_audit_rows_carry_no_text_and_tier2(rig: Rig) -> None:
    rig.book.propose(replace(req(), utterance_hash="ab" * 32))
    e = rig.audit[-1]
    assert e.tier == 2 and e.source_utterance_hash == "ab" * 32 and e.model is None
    assert e.target_key == DOOR_A.key and e.new_value == 1
