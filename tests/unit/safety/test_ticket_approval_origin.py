# Written for this repo (not from the private project).
"""Who may say yes: only the verified owner's own utterance, and never by default.

- An in-person "yes" confirms only when the utterance's origin is OWNER_VERIFIED. Speech that was
  merely heard (addressed or ambient), text the camera read and every other origin confirm nothing
  and decline nothing, however good the identity evidence handed in with them is.
- The evidence is judged on the flow's own clock: a stale record, a record from the future and a
  voice heard before the ticket existed are refused.
- A flow with no halt source or no live mode source wired approves nothing (the default refuses).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from aibrain.confirm import types as T
from aibrain.confirm.flow import ConfirmFlow, Tier2Evidence
from aibrain.confirm.tickets import TicketBook, TicketState
from aibrain.core.events import Origin

pytestmark = pytest.mark.safety

OWNER = "example-owner"
HANDLE = "example-owner@example.com"
CODE = "4827"
DIAL = T.Target(key="example-dial-1", service_type="dial", service_name="example dial")
NOT_THE_OWNER = [o for o in Origin if o is not Origin.OWNER_VERIFIED]


class Executor:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls += 1
        return T.SetResult(T.SetStatus.DONE, line="Done.", readback=action.value)


class Audit:
    def __init__(self) -> None:
        self.rows: list[T.AuditEvent] = []

    def append(self, event: T.AuditEvent) -> None:
        self.rows.append(event)


class Rig:
    """One open ticket (a dial setting the owner asked for by voice) at t = 1000 s."""

    def __init__(
        self,
        *,
        mode_source: Callable[[], T.Mode] | None = lambda: T.Mode.PRIVATE,
        halted: Callable[[], bool] | None = lambda: False,
    ) -> None:
        self.now = 1_000.0
        self.audit = Audit()
        self.book = TicketBook(
            ":memory:", owners={OWNER: HANDLE}, audit=self.audit, clock=lambda: self.now,
            code_source=lambda: CODE,
        )  # fmt: skip
        self.exe = Executor()
        self.flow = ConfirmFlow(
            self.book, self.exe, self.audit, lambda: self.now, mode_source=mode_source,
            halted=halted,
        )  # fmt: skip
        out = self.book.propose(
            T.Tier2Request(
                target=DIAL,
                characteristic="target_level",
                value=3,
                requester_person_id=OWNER,
                caller=T.Caller.OWNER,
                channel=T.Channel.VOICE,
                origin=Origin.OWNER_VERIFIED,
                mode=T.Mode.PRIVATE,
                owner_intent_matches=True,
            )
        )
        assert out.ticket_id is not None
        self.tid = out.ticket_id

    def evidence(self, **changes: object) -> Tier2Evidence:
        """Evidence as good as it gets, taken now: owner's voice and face, both just seen."""
        good = Tier2Evidence(
            voice_ok=True,
            face_ok=True,
            same_person=True,
            voice_age_s=0.0,
            face_age_s=0.0,
            unknown_present=False,
            mode=T.Mode.PRIVATE,
            at=self.now,
        )
        return replace(good, **changes)  # type: ignore[arg-type]

    def state(self) -> TicketState:
        t = self.book.get(self.tid)
        assert t is not None
        return t.state


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", NOT_THE_OWNER, ids=lambda o: o.name)
@pytest.mark.parametrize("word", ["yes", "confirm", "go ahead"])
async def test_a_yes_that_is_not_the_verified_owners_confirms_nothing(
    origin: Origin, word: str
) -> None:
    rig = Rig()
    rig.now += 5.0  # the "yes" comes 5 s after the owner's request
    out = await rig.flow.on_in_person(OWNER, word, rig.evidence(), origin)
    assert out is not None and out.status is T.SetStatus.DENIED and out.reason == "origin"
    assert rig.exe.calls == 0 and rig.state() is TicketState.PROPOSED
    assert rig.audit.rows[-1].result == "origin"


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", NOT_THE_OWNER, ids=lambda o: o.name)
async def test_a_no_that_is_not_the_verified_owners_declines_nothing(origin: Origin) -> None:
    rig = Rig()
    rig.now += 5.0
    out = await rig.flow.on_in_person(OWNER, "no", rig.evidence(), origin)
    assert out is not None and out.reason == "origin"
    assert rig.state() is TicketState.PROPOSED  # still there for the owner's own answer


@pytest.mark.asyncio
async def test_control_the_verified_owners_yes_runs_it_once() -> None:
    rig = Rig()
    rig.now += 5.0
    out = await rig.flow.on_in_person(OWNER, "yes", rig.evidence(), Origin.OWNER_VERIFIED)
    assert out is not None and out.status is T.SetStatus.DONE
    assert rig.exe.calls == 1 and rig.state() is TicketState.EXECUTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lag_s", "voice_age_s", "reason"),
    [
        (2.5, 0.0, "evidence_stale"),  # the record is older than the flow accepts
        (-1.0, 0.0, "evidence_stale"),  # a record stamped in the future
        (0.0, 6.0, "voice_before_ticket"),  # the voice was heard before the ticket existed
        (1.5, 9.0, "voice_stale"),  # 9 s old when taken, 10.5 s old by now
    ],
)
async def test_evidence_is_judged_on_the_flows_clock(
    lag_s: float, voice_age_s: float, reason: str
) -> None:
    rig = Rig()
    rig.now += 5.0
    ev = rig.evidence(voice_age_s=voice_age_s, at=rig.now - lag_s)
    out = await rig.flow.on_in_person(OWNER, "yes", ev, Origin.OWNER_VERIFIED)
    assert out is not None and out.reason == reason
    assert rig.exe.calls == 0 and rig.state() is TicketState.PROPOSED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing", "reason"), [("halted", "no_halt_source"), ("mode_source", "no_mode_source")]
)
async def test_a_flow_with_a_source_missing_approves_nothing(missing: str, reason: str) -> None:
    for path in ("message", "in_person"):
        rig = Rig(**{missing: None})  # type: ignore[arg-type]
        rig.now += 5.0
        if path == "message":
            out = await rig.flow.on_message(HANDLE, f"YES {CODE}")
        else:
            out = await rig.flow.on_in_person(OWNER, "yes", rig.evidence(), Origin.OWNER_VERIFIED)
        assert out is not None and out.status is T.SetStatus.DENIED and out.reason == reason, path
        assert rig.exe.calls == 0 and rig.state() is TicketState.PROPOSED


@pytest.mark.asyncio
async def test_a_flow_built_with_defaults_approves_nothing() -> None:
    rig = Rig(mode_source=None, halted=None)
    out = await rig.flow.on_message(HANDLE, f"YES {CODE}")
    assert out is not None and out.status is T.SetStatus.DENIED and rig.exe.calls == 0


@pytest.mark.asyncio
async def test_an_unreadable_mode_is_not_private() -> None:
    def broken() -> T.Mode:
        raise RuntimeError("mode unreadable")

    rig = Rig(mode_source=broken)
    out = await rig.flow.on_message(HANDLE, f"YES {CODE}")
    assert out is not None and out.reason == "public_mode" and rig.exe.calls == 0
    rig.now += 5.0
    out = await rig.flow.on_in_person(OWNER, "yes", rig.evidence(), Origin.OWNER_VERIFIED)
    assert out is not None and out.reason == "public_mode" and rig.exe.calls == 0


@pytest.mark.asyncio
async def test_in_person_also_needs_the_live_mode_to_be_private() -> None:
    rig = Rig(mode_source=lambda: T.Mode.PUBLIC)
    rig.now += 5.0
    out = await rig.flow.on_in_person(OWNER, "yes", rig.evidence(), Origin.OWNER_VERIFIED)
    assert out is not None and out.reason == "public_mode" and rig.exe.calls == 0
