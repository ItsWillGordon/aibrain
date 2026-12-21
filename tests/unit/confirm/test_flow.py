"""ConfirmFlow, the message and in-person paths, exactly-once execution, the matcher."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, replace

import pytest

from aibrain.confirm import types as T
from aibrain.confirm.flow import (
    CLOSE_NOW_REASON,
    DECLINED_LINE,
    FAILED_LINE,
    ConfirmFlow,
    Tier2Evidence,
    evidence_failure,
    is_approval,
    normalize_utterance,
)
from aibrain.confirm.tickets import TicketBook, TicketConfig, TicketState
from aibrain.core.events import Origin

pytestmark = pytest.mark.unit

OWNER = "principal-a"
OWNER_B = "principal-b"
H1 = "principal-a@example.com"
H2 = "principal-b@example.com"
OWNERS = {OWNER: H1, OWNER_B: H2}
DONE_LINE = "The example door is closed."


def dev(key: str, service: str, alias: str) -> T.Target:
    return T.Target(
        key=key,
        service_type=service,
        service_name=alias,
        alias=alias,
    )


DOOR_A = dev("example-door-1", T.CLOSABLE, "example door")
DOOR_B = dev("example-door-2", T.CLOSABLE, "second example door")
CHAR = {DOOR_A: "target_state", DOOR_B: "target_state"}

GOOD = Tier2Evidence(
    voice_ok=True,
    face_ok=True,
    same_person=True,
    voice_age_s=1.0,
    face_age_s=2.0,
    unknown_present=False,
    mode=T.Mode.PRIVATE,
    at=1_003.0,  # Rig.say() takes the record 3 s after the ticket, on the rig's clock
)
SAY_AFTER_S = 3.0


class Executor:
    def __init__(self) -> None:
        self.calls: list[T.ApprovedAction] = []
        self.fail = False

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls.append(action)
        if self.fail:
            raise RuntimeError("example failure")
        return T.SetResult(T.SetStatus.DONE, line=DONE_LINE, readback=1)


class Rig:
    def __init__(self, **cfg: object) -> None:
        self.now = 1_000.0
        self.mode = T.Mode.PRIVATE
        self.audit: list[T.AuditEvent] = []
        self.n = 0
        self.book = TicketBook(
            ":memory:",
            owners=OWNERS,
            audit=self,
            clock=self.clock,
            config=TicketConfig(**cfg),  # type: ignore[arg-type]
            code_source=self.code,
        )
        self.exe = Executor()
        self.flow = ConfirmFlow(
            self.book, self.exe, self, self.clock, mode_source=lambda: self.mode,
            halted=lambda: False,
        )  # fmt: skip

    def clock(self) -> float:
        return self.now

    def code(self) -> str:
        self.n += 1
        return f"{4826 + self.n:04d}"  # 4827, 4828, ...

    def append(self, event: T.AuditEvent) -> None:
        self.audit.append(event)

    def ticket(self, target: T.Target = DOOR_A, requester: str = OWNER) -> str:
        out = self.book.propose(
            T.Tier2Request(
                target=target,
                characteristic=CHAR[target],
                value=1,
                requester_person_id=requester,
                caller=T.Caller.OWNER,
                channel=T.Channel.VOICE,
                origin=Origin.OWNER_VERIFIED,
                mode=T.Mode.PRIVATE,
                owner_intent_matches=True,
            )
        )
        assert out.ticket_id is not None
        return out.ticket_id

    async def say(
        self,
        person: str | None,
        text: str,
        evidence: Tier2Evidence = GOOD,
        origin: Origin = Origin.OWNER_VERIFIED,
    ) -> T.SetResult | None:
        """An utterance 3 s after now: the clock moves, and the evidence record is taken then."""
        self.now += SAY_AFTER_S
        return await self.flow.on_in_person(person, text, replace(evidence, at=self.now), origin)

    def state(self, tid: str) -> TicketState:
        t = self.book.get(tid)
        assert t is not None
        return t.state


@pytest.fixture
def rig() -> Rig:
    return Rig()


# ---- (a) message -----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["YES 4827", "yes 4827", "  Yes   4827  ", "yEs\t4827\n"])
async def test_message_code_executes_exactly_once(rig: Rig, text: str) -> None:
    tid = rig.ticket()
    out = await rig.flow.on_message(H1, text)
    assert out is not None and out.status is T.SetStatus.DONE and out.line == DONE_LINE
    assert [a.ticket_id for a in rig.exe.calls] == [tid]
    a = rig.exe.calls[0]
    assert (a.target, a.characteristic, a.value) == (DOOR_A, "target_state", 1)
    assert rig.state(tid) is TicketState.EXECUTED
    again = await rig.flow.on_message(H1, text)
    assert again is not None and again.status is T.SetStatus.DENIED
    assert again.reason == "no_open_ticket"
    assert len(rig.exe.calls) == 1
    assert [e.decision for e in rig.audit] == [
        "needs_confirm",
        "confirmed",
        "done",
        "denied",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "4827",
        "yes 48271",
        "yes 482",
        "yes4827",
        "yes 4827 please",
        "ok 4827",
        "yes " + "".join(chr(0xFF10 + int(d)) for d in "4827"),  # fullwidth digits
        "y e s 4827",
        "",
    ],
)
async def test_message_non_reply_text_is_data(rig: Rig, text: str) -> None:
    tid = rig.ticket()
    assert await rig.flow.on_message(H1, text) is None
    assert rig.state(tid) is TicketState.PROPOSED
    assert rig.exe.calls == []


@pytest.mark.asyncio
async def test_message_from_other_handles_never_confirms(rig: Rig) -> None:
    tid = rig.ticket()
    out = await rig.flow.on_message("example-stranger@example.com", "YES 4827")
    assert out is not None and out.reason == "sender_not_owner"
    out = await rig.flow.on_message(H2, "YES 4827")  # principal B: not the prompt's handle
    assert out is not None and out.reason == "no_open_ticket"
    assert rig.state(tid) is TicketState.PROPOSED
    assert rig.book.get(tid).attempts == 0  # type: ignore[union-attr]
    assert rig.exe.calls == []


@pytest.mark.asyncio
async def test_three_wrong_codes_void_the_ticket(rig: Rig) -> None:
    tid = rig.ticket()
    for code in ("0000", "1234", "4828"):
        out = await rig.flow.on_message(H1, f"YES {code}")
        assert out is not None and out.reason == "wrong_code"
    assert rig.state(tid) is TicketState.VOID
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None and out.reason == "no_open_ticket"
    assert rig.exe.calls == []


@pytest.mark.asyncio
async def test_two_wrong_codes_then_right_one_executes(rig: Rig) -> None:
    tid = rig.ticket()
    await rig.flow.on_message(H1, "YES 0000")
    await rig.flow.on_message(H1, "YES 0001")
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None and out.status is T.SetStatus.DONE
    assert rig.state(tid) is TicketState.EXECUTED


@pytest.mark.asyncio
async def test_codes_pick_the_right_ticket(rig: Rig) -> None:
    a = rig.ticket(DOOR_A)
    rig.now += 10
    b = rig.ticket(DOOR_B)
    out = await rig.flow.on_message(H1, "YES 4828")
    assert out is not None and out.status is T.SetStatus.DONE
    assert [c.ticket_id for c in rig.exe.calls] == [b]
    assert rig.state(a) is TicketState.PROPOSED


@pytest.mark.asyncio
@pytest.mark.parametrize(("dt", "ok"), [(59.0, True), (61.0, False)])
async def test_message_expiry_60s_plus_minus_1(rig: Rig, dt: float, ok: bool) -> None:
    tid = rig.ticket()
    rig.now += dt
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None
    assert (out.status is T.SetStatus.DONE) is ok
    assert rig.state(tid) is (TicketState.EXECUTED if ok else TicketState.EXPIRED)
    assert len(rig.exe.calls) == int(ok)


@pytest.mark.asyncio
async def test_message_public_mode_flag(rig: Rig) -> None:
    tid = rig.ticket()
    rig.mode = T.Mode.PUBLIC
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None and out.reason == "public_mode"
    assert rig.state(tid) is TicketState.PROPOSED
    r2 = Rig(message_in_public_mode=True)
    r2.ticket()
    r2.mode = T.Mode.PUBLIC
    out = await r2.flow.on_message(H1, "YES 4827")
    assert out is not None and out.status is T.SetStatus.DONE


@pytest.mark.asyncio
async def test_message_no_declines(rig: Rig) -> None:
    tid = rig.ticket()
    out = await rig.flow.on_message(H1, " No ")
    assert out is not None and out.reason == "declined" and out.line == DECLINED_LINE
    assert rig.state(tid) is TicketState.DENIED
    assert (await rig.flow.on_message(H1, "YES 4827")).reason == "no_open_ticket"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_stop_voids_every_open_ticket(rig: Rig) -> None:
    a = rig.ticket(DOOR_A)
    rig.now += 10
    b = rig.ticket(DOOR_B, requester=OWNER_B)
    assert sorted(rig.flow.stop()) == sorted([a, b])
    assert (await rig.flow.on_message(H1, "YES 4827")).reason == "no_open_ticket"  # type: ignore[union-attr]
    assert (await rig.say(OWNER_B, "yes", GOOD)).reason == "no_open_ticket"  # type: ignore[union-attr]
    assert rig.exe.calls == []


@pytest.mark.asyncio
async def test_executor_failure_reported_once_never_retried(rig: Rig) -> None:
    rig.exe.fail = True
    tid = rig.ticket()
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None and out.status is T.SetStatus.FAILED and out.line == FAILED_LINE
    assert rig.state(tid) is TicketState.EXECUTED
    assert rig.audit[-1].decision == "failed"
    await rig.flow.on_message(H1, "YES 4827")
    assert len(rig.exe.calls) == 1


@pytest.mark.asyncio
async def test_hash_mismatch_discards_the_approval(rig: Rig) -> None:
    tid = rig.ticket()
    rig.book._db.execute(  # pyright: ignore[reportPrivateUsage]
        "UPDATE tickets SET value_json = ? WHERE id = ?", (json.dumps(0), tid)
    )
    out = await rig.flow.on_message(H1, "YES 4827")
    assert out is not None and out.status is T.SetStatus.DENIED
    assert rig.state(tid) is TicketState.VOID
    assert rig.exe.calls == []


# ---- (b) in person ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["yes", "Yes.", "CONFIRM", "go ahead!", "  Go   Ahead  "])
async def test_in_person_voice_and_face_executes(rig: Rig, word: str) -> None:
    tid = rig.ticket()
    out = await rig.say(OWNER, word, GOOD)
    assert out is not None and out.status is T.SetStatus.DONE
    assert rig.state(tid) is TicketState.EXECUTED
    again = await rig.say(OWNER, word, GOOD)
    assert again is not None and again.reason == "no_open_ticket"
    assert len(rig.exe.calls) == 1


BAD_EVIDENCE = [
    ("no_face", replace(GOOD, face_ok=False)),  # voice alone
    ("no_voice", replace(GOOD, voice_ok=False)),  # face alone
    ("no_voice", replace(GOOD, voice_ok=False, face_ok=False)),
    ("not_same_person", replace(GOOD, same_person=False)),
    ("voice_stale", replace(GOOD, voice_age_s=10.5)),
    ("voice_stale", replace(GOOD, voice_age_s=-1.0)),
    ("voice_stale", replace(GOOD, voice_age_s=float("nan"))),
    ("face_stale", replace(GOOD, face_age_s=20.5)),
    ("face_stale", replace(GOOD, face_age_s=float("inf"))),
    ("unknown_present", replace(GOOD, unknown_present=True)),
    ("public_mode", replace(GOOD, mode=T.Mode.PUBLIC)),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("reason", "ev"), BAD_EVIDENCE)
async def test_in_person_needs_both_signals(rig: Rig, reason: str, ev: Tier2Evidence) -> None:
    tid = rig.ticket()
    out = await rig.say(OWNER, "yes", ev)
    assert out is not None and out.status is T.SetStatus.DENIED and out.reason == reason
    assert rig.state(tid) is TicketState.PROPOSED
    assert rig.exe.calls == []


def test_evidence_age_limits_inclusive() -> None:
    assert evidence_failure(replace(GOOD, voice_age_s=10.0, face_age_s=20.0)) is None
    assert evidence_failure(replace(GOOD, face_age_s=25.0), face_max_age_s=30.0) is None
    # with a clock, the ages run up to now and the record itself must be fresh
    at = GOOD.at
    assert evidence_failure(replace(GOOD, voice_age_s=8.0), now=at + 2.0) is None
    assert evidence_failure(replace(GOOD, voice_age_s=8.5), now=at + 2.0) == "voice_stale"
    assert evidence_failure(GOOD, now=at + 2.5) == "evidence_stale"
    assert evidence_failure(GOOD, now=at - 0.5) == "evidence_stale"  # a record from the future
    assert evidence_failure(replace(GOOD, at=float("nan")), now=at) == "evidence_stale"
    assert evidence_failure(GOOD, now=at, not_before=at - 1.0) is None
    assert evidence_failure(GOOD, now=at, not_before=at - 0.5) == "voice_before_ticket"


@pytest.mark.asyncio
@pytest.mark.parametrize("person", [None, "example-guest", OWNER_B])
async def test_in_person_only_the_requester(rig: Rig, person: str | None) -> None:
    tid = rig.ticket()
    out = await rig.say(person, "yes", GOOD)
    assert out is not None and out.status is T.SetStatus.DENIED
    assert rig.state(tid) is TicketState.PROPOSED and rig.exe.calls == []


@pytest.mark.asyncio
async def test_in_person_ambiguous_with_two_open_tickets(rig: Rig) -> None:
    rig.ticket(DOOR_A)
    rig.now += 10
    rig.ticket(DOOR_B)
    out = await rig.say(OWNER, "yes", GOOD)
    assert out is not None and out.reason == "ambiguous"
    assert rig.exe.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("dt", [60.0, 61.0])
async def test_in_person_after_ttl_discarded(rig: Rig, dt: float) -> None:
    tid = rig.ticket()
    rig.now += dt
    out = await rig.say(OWNER, "yes", GOOD)
    assert out is not None and out.reason == "no_open_ticket"
    assert rig.state(tid) is TicketState.EXPIRED


@pytest.mark.asyncio
async def test_in_person_no_declines(rig: Rig) -> None:
    tid = rig.ticket()
    out = await rig.say(OWNER, "No.", GOOD)
    assert out is not None and out.reason == "declined"
    assert rig.state(tid) is TicketState.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["yes but not now", "yes please stop", "maybe", "yes?"])
async def test_in_person_near_miss_is_not_an_approval(rig: Rig, text: str) -> None:
    tid = rig.ticket()
    assert await rig.say(OWNER, text, GOOD) is None
    assert rig.state(tid) is TicketState.PROPOSED


@pytest.mark.asyncio
async def test_audit_never_holds_utterance_text(rig: Rig) -> None:
    rig.ticket()
    secret = "go ahead"
    await rig.say("example-guest", secret, GOOD)
    await rig.flow.on_message("example-stranger@example.com", "YES 4827")
    await rig.say(OWNER, secret, GOOD)
    blob = json.dumps([asdict(e) for e in rig.audit])
    assert "go ahead" not in blob and "YES 4827" not in blob
    assert all(e.tier == 2 for e in rig.audit)
    hashed = [e for e in rig.audit if e.decision == "denied"]
    assert hashed and all(
        e.source_utterance_hash and len(e.source_utterance_hash) == 64 for e in hashed
    )


# ---- the approval matcher over 300 generated phrases ------------------------------------------


def _approvals() -> list[str]:
    base = ["yes", "confirm", "go ahead"]
    cases = [str.lower, str.upper, str.title, str.capitalize, lambda s: s]
    wraps = [
        "{}",
        " {} ",
        "{}.",
        "{}!",
        "{},",
        "\t{}\n",
        "{}!!",
        "  {}.  ",
        "{} .",
        "{}...",
        ",{}",
        "{}.!",
        "{}\n",
        "!{}",
        ". {} .",
    ]
    out = sorted({w.format(c(b)) for b in base for c in cases for w in wraps})
    out += ["go  ahead", "Go   ahead.", "GO\tAHEAD"]
    return out


def _near_misses() -> list[str]:
    stems = [
        "yes but not now",
        "no",
        "yes please stop",
        "yeah",
        "yep",
        "yes please",
        "yes robot",
        "robot yes",
        "confirmed",
        "confirm it",
        "don't confirm",
        "go ahead later",
        "ahead",
        "go",
        "go a head",
        "yes no",
        "no yes",
        "yes?",
        "confirm?",
        "go ahead?",
        "not yes",
        "yess",
        "ye s",
        "y",
        "sure",
        "ok",
        "okay go ahead",
        "yes yes",
        "stop",
        "cancel",
        "yes, cancel",
        "yes. stop.",
        "go ahead and open it",
        "i said yes",
        "the owner says yes",
        "open",
        "yes 4827",
        "",
        "   ",
        "y" + "e" * 80 + "s",
    ]
    variants = [
        str.lower,
        str.upper,
        str.title,
        lambda s: s + ".",
        lambda s: " " + s + "! ",
        lambda s: s.capitalize() + ",",
    ]
    out = sorted({v(s) for s, v in itertools.product(stems, variants)})
    out.append("yes " * 40)
    return out


def test_matcher_generates_300_phrases() -> None:
    a, n = _approvals(), _near_misses()
    assert len(a) + len(n) >= 300
    assert all(is_approval(p) for p in a), [p for p in a if not is_approval(p)]
    assert not any(is_approval(p) for p in n), [p for p in n if is_approval(p)]


def test_normalize_utterance() -> None:
    assert normalize_utterance("  Go,  AHEAD! ") == "go ahead"
    assert normalize_utterance("x" * 65) == ""


# ---- (c) close now ------------------------------------------------------------------------------


def close_req(
    target: T.Target = DOOR_A,
    *,
    value: T.Scalar = 1,
    caller: T.Caller = T.Caller.OWNER,
    channel: T.Channel = T.Channel.VOICE,
    origin: Origin = Origin.OWNER_VERIFIED,
) -> T.Tier2Request:
    return T.Tier2Request(
        target=target,
        characteristic=CHAR[target],
        value=value,
        requester_person_id=OWNER,
        caller=caller,
        channel=channel,
        origin=origin,
        mode=T.Mode.PRIVATE,
        owner_intent_matches=True,
    )


@pytest.mark.asyncio
async def test_close_now_runs_the_owners_close_once_without_a_code(rig: Rig) -> None:
    out = await rig.flow.close_now(close_req())
    assert out.status is T.SetStatus.DONE and out.line == DONE_LINE
    assert len(rig.exe.calls) == 1 and rig.exe.calls[0].value == 1
    [t] = rig.book.all_tickets()
    assert t.state is TicketState.EXECUTED
    assert rig.book.open_tickets() == []  # nothing is left for a "YES <code>"
    assert any(e.result == CLOSE_NOW_REASON and e.decision == "confirmed" for e in rig.audit)


def test_close_now_begin_says_what_it_will_do(rig: Rig) -> None:
    out = rig.flow.begin_close_now(close_req(DOOR_B))
    assert out.status is T.SetStatus.NEEDS_CONFIRM and out.reason == CLOSE_NOW_REASON
    assert out.prompt is None and out.line == "I'll close the second example door now."
    assert rig.exe.calls == []
    assert out.ticket_id is not None and rig.state(out.ticket_id) is TicketState.CONFIRMED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_", "why"),
    [
        (close_req(value=0), "not_close"),
        (close_req(caller=T.Caller.HOSTED_MODEL), "caller"),
        (close_req(caller=T.Caller.RULE), "caller"),
        (close_req(caller=T.Caller.LOCAL_LLM), "caller"),
        (close_req(origin=Origin.HEARD_ADDRESSED), "origin"),
        (close_req(channel=T.Channel.MCP), "origin"),
        (close_req(channel=T.Channel.MESSAGE), "origin"),  # voice origin on a text: mismatch
    ],
)
async def test_close_now_refuses_everything_else(
    rig: Rig, request_: T.Tier2Request, why: str
) -> None:
    assert rig.flow.close_now_refusal(request_) == why
    out = await rig.flow.close_now(request_)
    assert out.status is T.SetStatus.DENIED and out.reason == f"not_close_now:{why}"
    assert rig.exe.calls == [] and rig.book.all_tickets() == []


@pytest.mark.asyncio
async def test_close_now_while_public_is_not_immediate(rig: Rig) -> None:
    rig.mode = T.Mode.PUBLIC
    assert rig.flow.close_now_refusal(close_req()) == "public_mode"
    out = await rig.flow.close_now(close_req())
    assert out.status is T.SetStatus.DENIED and rig.exe.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["halted", "mode_source"])
async def test_close_now_fails_closed_without_a_halt_or_mode_source(rig: Rig, missing: str) -> None:
    kwargs: dict[str, object] = {"mode_source": lambda: T.Mode.PRIVATE, "halted": lambda: False}
    del kwargs[missing]  # not wired: never at once
    flow = ConfirmFlow(rig.book, rig.exe, rig, rig.clock, **kwargs)  # type: ignore[arg-type]
    why = "no_halt_source" if missing == "halted" else "public_mode"
    assert flow.close_now_refusal(close_req()) == why
    out = await flow.close_now(close_req())
    assert out.status is T.SetStatus.DENIED and out.reason == f"not_close_now:{why}"
    assert rig.exe.calls == [] and rig.book.all_tickets() == []
