# Written for this repo (not from the private project).
"""`ConfirmFlow.request`: the owner's own close runs at once, everything else becomes a ticket."""

from __future__ import annotations

import pytest

from aibrain.confirm import types as T
from aibrain.confirm.flow import ConfirmFlow
from aibrain.confirm.tickets import TicketBook, TicketState
from aibrain.core.events import Origin

pytestmark = pytest.mark.unit

OWNER = "example-owner"
HANDLE = "example-owner@example.com"
CODE = "4827"
DOOR = T.Target(key="example-door-1", service_type=T.CLOSABLE, service_name="example door")
DIAL = T.Target(key="example-dial-1", service_type="dial", service_name="example dial")


class Executor:
    def __init__(self) -> None:
        self.calls: list[T.ApprovedAction] = []

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls.append(action)
        return T.SetResult(T.SetStatus.DONE, line="Done.", readback=action.value)


class Audit:
    def append(self, event: T.AuditEvent) -> None:
        return None


def build() -> tuple[TicketBook, ConfirmFlow, Executor]:
    book = TicketBook(
        ":memory:", owners={OWNER: HANDLE}, audit=Audit(), clock=lambda: 1_000.0,
        code_source=lambda: CODE, fmt_time=lambda ts: "14:05",
    )  # fmt: skip
    exe = Executor()
    flow = ConfirmFlow(
        book, exe, Audit(), lambda: 1_000.0, mode_source=lambda: T.Mode.PRIVATE,
        halted=lambda: False,
    )  # fmt: skip
    return book, flow, exe


def ask(
    target: T.Target,
    char: str,
    value: T.Scalar,
    *,
    caller: T.Caller = T.Caller.OWNER,
    channel: T.Channel = T.Channel.VOICE,
    origin: Origin = Origin.OWNER_VERIFIED,
) -> T.Tier2Request:
    return T.Tier2Request(
        target=target,
        characteristic=char,
        value=value,
        requester_person_id=OWNER,
        caller=caller,
        channel=channel,
        origin=origin,
        mode=T.Mode.PRIVATE,
        owner_intent_matches=True,
    )


@pytest.mark.asyncio
async def test_the_owners_close_runs_at_once_with_no_prompt() -> None:
    book, flow, exe = build()
    out = await flow.request(ask(DOOR, "target_state", 1))
    assert out.status is T.SetStatus.DONE and out.prompt is None
    assert [(a.target, a.value) for a in exe.calls] == [(DOOR, 1)]
    assert [t.state for t in book.all_tickets()] == [TicketState.EXECUTED]


@pytest.mark.asyncio
async def test_any_other_action_waits_for_the_owners_code() -> None:
    _book, flow, exe = build()
    out = await flow.request(ask(DIAL, "target_level", 3))
    assert out.status is T.SetStatus.NEEDS_CONFIRM and exe.calls == []
    assert out.prompt == (
        "You asked me to set the example dial target level to 3 (by voice, 14:05). "
        "Confirm? Reply YES 4827 within 60 seconds."
    )
    done = await flow.on_message(HANDLE, f"YES {CODE}")
    assert done is not None and done.status is T.SetStatus.DONE and len(exe.calls) == 1
    again = await flow.on_message(HANDLE, f"YES {CODE}")
    assert again is not None and again.reason == "no_open_ticket" and len(exe.calls) == 1


@pytest.mark.asyncio
async def test_a_close_a_model_asked_for_is_a_ticket_not_at_once() -> None:
    book, flow, exe = build()
    out = await flow.request(
        ask(DOOR, "target_state", 1, caller=T.Caller.HOSTED_MODEL, channel=T.Channel.MCP)
    )
    assert out.status is T.SetStatus.NEEDS_CONFIRM and out.prompt is not None
    assert exe.calls == [] and [t.state for t in book.all_tickets()] == [TicketState.PROPOSED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin", [Origin.HEARD_AMBIENT, Origin.HEARD_ADDRESSED, Origin.SEEN_TEXT, Origin.MESSAGE_OTHER]
)
@pytest.mark.parametrize("target", [(DOOR, "target_state", 1), (DIAL, "target_level", 3)])
async def test_an_untrusted_origin_gets_neither(
    origin: Origin, target: tuple[T.Target, str, int]
) -> None:
    book, flow, exe = build()
    out = await flow.request(ask(*target, origin=origin))
    assert out.status is T.SetStatus.DENIED and out.reason == "origin"
    assert exe.calls == [] and book.all_tickets() == []


@pytest.mark.asyncio
async def test_opening_is_refused_on_every_path() -> None:
    book, flow, exe = build()
    out = await flow.request(ask(DOOR, "target_state", 0))
    assert out.status is T.SetStatus.DENIED and out.reason == "close_only"
    assert out.line == T.CANT_OPEN_LINE and exe.calls == [] and book.all_tickets() == []
