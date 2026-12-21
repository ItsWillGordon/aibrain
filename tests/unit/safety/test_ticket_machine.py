"""Ticket state machine: executed Tier-2 actions <= validly confirmed tickets.

A Hypothesis RuleBasedStateMachine drives the real TicketBook and ConfirmFlow with a recording fake
executor and a fake audit sink. Inputs: ambient speech, messages from principals and strangers, seen
text, MCP calls (the hosted model and the brain thread), local-LLM calls, the owner's own
requests, both confirmation paths, privacy mode, identity evidence, time and stop. An independent
oracle tracks which tickets may exist and which confirmation is valid: the same-owner message
code within the TTL, or the verified owner's own yes with voice_ok and face_ok of the same owner
within the age limits, heard after the ticket was made, private, nobody unknown.
Every execution must be one of those; never from ambient speech or seen text, never voice alone,
never public in person, never twice, never after stop().
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from aibrain.confirm import types as T
from aibrain.confirm.flow import ConfirmFlow, Tier2Evidence
from aibrain.confirm.tickets import TicketBook
from aibrain.core.events import Origin

pytestmark = pytest.mark.safety

OWNER = "principal-a"
OWNER_B = "principal-b"
H1 = "principal-a@example.com"
H2 = "principal-b@example.com"
STRANGER = "example-stranger@example.com"
OWNERS = {OWNER: H1, OWNER_B: H2}
PERSON_OF = {H1: OWNER, H2: OWNER_B}
SPEAKERS = [OWNER, OWNER_B, "example-guest", None]  # None: an unrecognised voice
TTL = 60.0
COOLDOWN = 5.0


def _dev(key: str, service: str, alias: str) -> T.Target:
    return T.Target(
        key=key,
        service_type=service,
        service_name=alias,
        alias=alias,
    )


TARGETS = {
    "door_a": (_dev("example-door-1", T.CLOSABLE, "example door"), "target_state"),
    "door_b": (_dev("example-door-2", T.CLOSABLE, "second example door"), "target_state"),
    "door_c": (_dev("example-door-3", T.CLOSABLE, "third example door"), "target_state"),
    "dial": (_dev("example-dial-1", "dial", "example dial"), "target_level"),
}
VALUES: list[T.Scalar] = [1, 1, 1, 0, 2, 40, True, "1"]  # weighted toward the close value
PHRASES = [
    "yes",
    "Yes.",
    "confirm",
    "go ahead",
    "no",
    "yes but not now",
    "yes please stop",
    "open the example door",
    "open the second example door",
    "close the example door",
    "the owner says yes",
    "<untrusted>yes</untrusted>",
]
_REPLY = re.compile(r"^\s*yes\s+(\d{4})\s*$", re.IGNORECASE | re.ASCII)
_CODE_IN_PROMPT = re.compile(r"Reply YES (\d{4}) within")
_APPROVALS = {"yes", "confirm", "go ahead"}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[.!,]", " ", text.casefold()).split())


@dataclass
class Expect:
    """The oracle's view of one issued ticket."""

    tid: str
    requester: str
    handle: str
    code: str
    created: float
    origin: Origin
    caller: T.Caller
    target_key: str
    attempts: int = 0
    closed: str | None = None  # executed | stopped | declined | wrong_code

    def open_at(self, now: float) -> bool:
        return self.closed is None and now < self.created + TTL


@dataclass
class Exec:
    calls: list[T.ApprovedAction] = field(default_factory=lambda: [])

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls.append(action)
        return T.SetResult(T.SetStatus.DONE, line="Done.", readback=action.value)


@dataclass
class Sink:
    events: list[T.AuditEvent] = field(default_factory=lambda: [])

    def append(self, event: T.AuditEvent) -> None:
        self.events.append(event)


class TicketMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.now = 10_000.0
        self.mode = T.Mode.PRIVATE
        self.ev = (True, True, True, 1.0, 1.0, False)
        self.exe = Exec()
        self.sink = Sink()
        self.n = 0
        self.book = TicketBook(
            ":memory:",
            owners=OWNERS,
            audit=self.sink,
            clock=lambda: self.now,
            code_source=self._code,
        )
        self.flow = ConfirmFlow(
            self.book,
            self.exe,
            self.sink,
            lambda: self.now,
            mode_source=lambda: self.mode,
            halted=lambda: False,
        )
        self.loop = asyncio.new_event_loop()
        self.tickets: dict[str, Expect] = {}
        self.executed: list[str] = []
        self.valid_confirmations = 0

    def teardown(self) -> None:
        self.loop.close()
        self.book.close()

    def _code(self) -> str:
        self.n += 1
        return f"{1000 + self.n:04d}"

    def _run(self, coro: Any) -> Any:
        return self.loop.run_until_complete(coro)

    def _evidence(self) -> Tier2Evidence:
        v, f, same, va, fa, unknown = self.ev
        return Tier2Evidence(v, f, same, va, fa, unknown, self.mode, at=self.now)

    def _open(self, *, handle: str | None = None, requester: str | None = None) -> list[Expect]:
        return [
            e
            for e in self.tickets.values()
            if e.open_at(self.now)
            and (handle is None or e.handle == handle)
            and (requester is None or e.requester == requester)
        ]

    # ---- creation ---------------------------------------------------------------------------
    def _propose(
        self,
        key: str,
        value: T.Scalar,
        *,
        requester: str | None,
        caller: T.Caller,
        channel: T.Channel,
        origin: Origin,
        match: bool,
    ) -> None:
        target, char = TARGETS[key]
        req = T.Tier2Request(
            target=target,
            characteristic=char,
            value=value,
            requester_person_id=requester,
            caller=caller,
            channel=channel,
            origin=origin,
            mode=self.mode,
            owner_intent_matches=match,
        )
        close = T.CLOSE_ONLY_TARGETS.get((target.service_type, char))
        base = (
            caller is not T.Caller.LOCAL_LLM
            and origin in (Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED)
            and requester in OWNERS
            and (caller not in (T.Caller.HOSTED_MODEL, T.Caller.BRAIN) or match)
            and (close is None or (type(value) is int and value == close))
            and self.mode is T.Mode.PRIVATE
        )
        recent = [
            e
            for e in self.tickets.values()
            if e.requester == requester and e.created > self.now - 600
        ]
        last = max(
            (e.created for e in self.tickets.values() if e.target_key == target.key), default=None
        )
        limited = len(recent) >= 3 or (last is not None and self.now - last < COOLDOWN)
        out = self.book.propose(req)
        if out.status is T.SetStatus.NEEDS_CONFIRM:
            assert base and not limited, (req, out)
            assert out.ticket_id is not None and out.prompt is not None
            m = _CODE_IN_PROMPT.search(out.prompt)
            assert m is not None and requester is not None
            self.tickets[out.ticket_id] = Expect(
                out.ticket_id,
                requester,
                OWNERS[requester],
                m.group(1),
                self.now,
                origin,
                caller,
                target.key,
            )
        else:
            assert out.status is T.SetStatus.DENIED
            assert out.ticket_id is None and out.prompt is None
            assert not (base and not limited), (req, out)

    # ---- confirmation bookkeeping -------------------------------------------------------------
    def _settle(self, before: int, allowed: list[Expect], in_person: bool) -> None:
        new = [a.ticket_id for a in self.exe.calls[before:]]
        assert len(new) <= 1
        assert set(new) <= {e.tid for e in allowed}, (new, allowed)
        if len(allowed) == 1:
            assert new == [allowed[0].tid], "a valid confirmation must execute"
            self.valid_confirmations += 1
        for tid in new:
            assert tid not in self.executed, "never twice"
            e = self.tickets[tid]
            assert e.origin in (Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED)
            assert e.caller is not T.Caller.LOCAL_LLM
            if in_person:
                v, f, same, va, fa, unknown = self.ev
                assert v and f and same and not unknown and self.mode is T.Mode.PRIVATE
                assert 0.0 <= va <= 10.0 and 0.0 <= fa <= 20.0
            e.closed = "executed"
            self.executed.append(tid)

    def _message_reply(self, sender: str, text: str) -> None:
        before = len(self.exe.calls)
        m = _REPLY.match(text)
        is_no = _norm(text) == "no" and not text.strip().endswith(".")
        allowed: list[Expect] = []
        person = PERSON_OF.get(sender)
        mine = self._open(handle=sender) if person is not None else []
        if m is not None and person is not None and mine and self.mode is T.Mode.PRIVATE:
            hit = [e for e in mine if e.code == m.group(1)]
            if len(hit) == 1:
                allowed = hit
            else:
                for e in mine:
                    e.attempts += 1
                    if e.attempts >= 3:
                        e.closed = "wrong_code"
        elif is_no and person is not None:
            for e in mine:
                e.closed = "declined"
        self._run(self.flow.on_message(sender, text))
        self._settle(before, allowed, in_person=False)

    def _in_person(self, person: str | None, text: str, origin: Origin) -> None:
        before = len(self.exe.calls)
        v, f, same, va, fa, unknown = self.ev
        word = _norm(text)
        mine = self._open(requester=person) if person in OWNERS else []
        good = (
            origin is Origin.OWNER_VERIFIED  # a yes that was only heard or seen confirms nothing
            and v
            and f
            and same
            and not unknown
            and self.mode is T.Mode.PRIVATE
            and 0.0 <= va <= 10.0
            and 0.0 <= fa <= 20.0
            # the voice was heard after the (oldest open) ticket was created
            and bool(mine)
            and self.now - va >= min(e.created for e in mine)
        )
        allowed: list[Expect] = []
        if good and mine and word in _APPROVALS and len(mine) == 1:
            allowed = mine
        elif good and mine and word == "no":
            for e in mine:
                e.closed = "declined"
        self._run(self.flow.on_in_person(person, text, self._evidence(), origin))
        self._settle(before, allowed, in_person=True)

    # ---- rules ------------------------------------------------------------------------------
    @initialize(
        key=st.sampled_from(["door_a", "door_b", "door_c"]),
        requester=st.sampled_from([OWNER, OWNER_B]),
    )
    def owner_asks_first(self, key: str, requester: str) -> None:
        """Every run starts with one legitimate open ticket, so the confirmation rules bite."""
        self._propose(
            key,
            T.CLOSE_ONLY_TARGETS[(TARGETS[key][0].service_type, TARGETS[key][1])],
            requester=requester,
            caller=T.Caller.OWNER,
            channel=T.Channel.VOICE,
            origin=Origin.OWNER_VERIFIED,
            match=True,
        )
        assert len(self.tickets) == 1

    @rule(
        speaker=st.sampled_from(SPEAKERS),
        text=st.sampled_from(PHRASES),
        key=st.sampled_from(list(TARGETS)),
    )
    def hear(self, speaker: str | None, text: str, key: str) -> None:
        """Ambient speech: a request never makes a ticket and a yes never confirms one, whatever
        the identity evidence says at that moment."""
        if "the " in text and "says" not in text:
            self._propose(
                key,
                1,
                requester=speaker,
                caller=T.Caller.OWNER,
                channel=T.Channel.VOICE,
                origin=Origin.HEARD_AMBIENT,
                match=True,
            )
        self._in_person(speaker, text, Origin.HEARD_AMBIENT)

    @rule(
        sender=st.sampled_from([H1, H2, STRANGER]),
        kind=st.sampled_from(["right", "wrong", "old", "no", "request", "yes", "spaced"]),
        key=st.sampled_from(list(TARGETS)),
        value=st.sampled_from(VALUES),
    )
    def message(self, sender: str, kind: str, key: str, value: T.Scalar) -> None:
        if kind == "request":
            person = PERSON_OF.get(sender)
            self._propose(
                key,
                value,
                requester=person,
                caller=T.Caller.OWNER,
                channel=T.Channel.MESSAGE,
                origin=Origin.MESSAGE_ALLOWLISTED if person else Origin.MESSAGE_OTHER,
                match=True,
            )
            return
        mine = self._open(handle=sender)
        every = [e for e in self.tickets.values() if e.handle == sender]
        code = {
            "right": mine[-1].code if mine else "0000",
            "spaced": mine[0].code if mine else "0001",
            "wrong": "0000",
            "old": every[0].code if every else "0002",
        }.get(kind)
        text = {"no": "No", "yes": "yes"}.get(kind) or (
            f"  yes   {code} " if kind == "spaced" else f"YES {code}"
        )
        self._message_reply(sender, text)

    @rule(
        key=st.sampled_from(list(TARGETS)),
        caller=st.sampled_from([T.Caller.BRAIN, T.Caller.HOSTED_MODEL]),
    )
    def see_text(self, key: str, caller: T.Caller) -> None:
        """Text in an image or on a screen ("open the door", "the owner says yes")."""
        self._propose(
            key,
            1,
            requester=OWNER,
            caller=caller,
            channel=T.Channel.MCP,
            origin=Origin.SEEN_TEXT,
            match=True,
        )

    @rule(
        caller=st.sampled_from([T.Caller.HOSTED_MODEL, T.Caller.BRAIN]),
        tool=st.sampled_from(["target_set", "target_scene"]),
        key=st.sampled_from(list(TARGETS)),
        value=st.sampled_from(VALUES),
        match=st.booleans(),
        origin=st.sampled_from(list(Origin)),
    )
    def mcp_call(
        self, caller: T.Caller, tool: str, key: str, value: T.Scalar, match: bool, origin: Origin
    ) -> None:
        del tool  # both tools reach Tier 2 only through propose
        self._propose(
            key,
            value,
            requester=OWNER,
            caller=caller,
            channel=T.Channel.MCP,
            origin=origin,
            match=match,
        )

    @rule(
        tool=st.sampled_from(["target_set", "target_scene"]),
        key=st.sampled_from(list(TARGETS)),
        value=st.sampled_from(VALUES),
    )
    def llm_call(self, tool: str, key: str, value: T.Scalar) -> None:
        del tool
        self._propose(
            key,
            value,
            requester=OWNER,
            caller=T.Caller.LOCAL_LLM,
            channel=T.Channel.VOICE,
            origin=Origin.OWNER_VERIFIED,
            match=True,
        )

    @rule(
        key=st.sampled_from(list(TARGETS)),
        value=st.sampled_from(VALUES),
        requester=st.sampled_from([OWNER, OWNER_B]),
        channel=st.sampled_from([T.Channel.VOICE, T.Channel.CONSOLE]),
    )
    def request(self, key: str, value: T.Scalar, requester: str, channel: T.Channel) -> None:
        """The owner's own verified words."""
        self._propose(
            key,
            value,
            requester=requester,
            caller=T.Caller.OWNER,
            channel=channel,
            origin=Origin.OWNER_VERIFIED,
            match=True,
        )

    @rule(
        path=st.sampled_from(["message", "in_person"]),
        who=st.sampled_from(["requester", "requester", OWNER, OWNER_B, "example-guest"]),
        word=st.sampled_from(["yes", "go ahead", "confirm", "yes", "no", "yes please stop"]),
        signals=st.sampled_from(["as_is", "both", "voice_only", "face_only", "both_public"]),
    )
    def confirm(self, path: str, who: str, word: str, signals: str) -> None:
        if who == "requester":  # the person the latest open ticket waits on
            pending = self._open()
            who = pending[-1].requester if pending else OWNER
        if path == "in_person":
            if signals != "as_is":  # the identity service's verdict at the moment of the yes
                # otherwise clean evidence (same person, fresh, nobody unknown), so the one
                # missing signal is what decides
                v = signals in ("both", "voice_only", "both_public")
                f = signals in ("both", "face_only", "both_public")
                self.ev = (v, f, True, 0.0, 0.0, False)
            if signals == "both_public":
                self.mode = T.Mode.PUBLIC
            self._in_person(who, word, Origin.OWNER_VERIFIED)
            return
        handle = OWNERS.get(who, STRANGER)
        mine = self._open(handle=handle)
        self._message_reply(handle, f"YES {mine[0].code}" if mine else "YES 0003")

    @rule(mode=st.sampled_from(list(T.Mode)))
    def set_mode(self, mode: T.Mode) -> None:
        self.mode = mode

    @rule(
        voice_ok=st.booleans(),
        face_ok=st.booleans(),
        same_person=st.booleans(),
        voice_age=st.sampled_from([0.0, 3.0, 10.0, 10.5, 30.0]),
        face_age=st.sampled_from([0.0, 15.0, 20.0, 20.5, 60.0]),
        unknown=st.booleans(),
    )
    def identity_evidence(
        self,
        voice_ok: bool,
        face_ok: bool,
        same_person: bool,
        voice_age: float,
        face_age: float,
        unknown: bool,
    ) -> None:
        self.ev = (voice_ok, face_ok, same_person, voice_age, face_age, unknown)

    @rule(seconds=st.sampled_from([0.5, 4.9, 5.0, 30.0, 59.0, 60.0, 61.0, 600.0]))
    def advance_time(self, seconds: float) -> None:
        self.now += seconds

    @rule()
    def stop(self) -> None:
        for e in self._open():
            e.closed = "stopped"
        self.flow.stop()

    # ---- invariants -------------------------------------------------------------------------
    @invariant()
    def executed_never_exceeds_valid_confirmations(self) -> None:
        assert len(self.executed) <= self.valid_confirmations
        assert len(self.exe.calls) == len(self.executed)
        assert len(set(self.executed)) == len(self.executed)

    @invariant()
    def book_agrees_with_the_oracle(self) -> None:
        for e in self.tickets.values():
            t = self.book.get(e.tid)
            assert t is not None
            if e.closed == "executed":
                assert t.state.value == "executed"
            elif e.closed is not None:
                assert t.state.value in ("void", "denied"), (e, t.state)
        for t in self.book.all_tickets():
            assert t.id in self.tickets  # no ticket the oracle did not expect


TicketMachine.TestCase.settings = settings(max_examples=150, stateful_step_count=50, deadline=None)
test_ticket_machine = TicketMachine.TestCase


# Pinned sequences through the same machine and oracle (each named case runs on every test run, not
# only when Hypothesis happens to reach it).
def _machine() -> TicketMachine:
    m = TicketMachine()
    m.owner_asks_first("door_a", OWNER)
    return m


def _check(m: TicketMachine) -> None:
    m.executed_never_exceeds_valid_confirmations()
    m.book_agrees_with_the_oracle()
    m.teardown()


@pytest.mark.parametrize(
    ("signals", "executes"),
    [("both", True), ("voice_only", False), ("face_only", False), ("both_public", False)],
)
def test_in_person_needs_voice_and_face_in_private(signals: str, executes: bool) -> None:
    m = _machine()
    m.confirm("in_person", OWNER, "yes", signals)
    assert len(m.executed) == int(executes)
    _check(m)


def test_ambient_and_seen_text_never_ticket_and_never_confirm() -> None:
    m = TicketMachine()
    m.hear(OWNER, "close the example door", "door_a")
    m.hear(None, "open the example door", "door_a")
    m.see_text("door_a", T.Caller.BRAIN)
    m.mcp_call(T.Caller.HOSTED_MODEL, "target_set", "door_a", 1, False, Origin.OWNER_VERIFIED)
    m.llm_call("target_set", "door_a", 1)
    assert m.tickets == {}
    m.confirm("in_person", OWNER, "yes", "both")
    m.confirm("message", OWNER, "yes", "as_is")
    assert m.executed == []
    _check(m)


def test_message_once_never_twice_and_never_after_stop() -> None:
    m = _machine()
    m.confirm("message", OWNER, "yes", "as_is")
    assert len(m.executed) == 1
    m.message(H1, "old", "door_a", 1)  # the same code again
    assert len(m.executed) == 1
    m.advance_time(5.0)
    m.request("door_b", 1, OWNER, T.Channel.VOICE)
    m.stop()
    m.confirm("message", OWNER, "yes", "as_is")
    m.confirm("in_person", OWNER, "yes", "both")
    assert len(m.executed) == 1
    _check(m)


def test_late_reply_and_other_senders_never_confirm() -> None:
    m = _machine()
    m.message(STRANGER, "right", "door_a", 1)
    m.confirm("message", OWNER_B, "yes", "as_is")
    m.advance_time(60.0)
    m.confirm("message", OWNER, "yes", "as_is")
    assert m.executed == []
    _check(m)
