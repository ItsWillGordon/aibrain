# Written for this repo (not from the private project).
"""While the halt latch is set, or cannot be read, no approval runs and open tickets are voided."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from aibrain.confirm import types as T
from aibrain.confirm.flow import ConfirmFlow
from aibrain.confirm.tickets import TicketBook, TicketState
from aibrain.core.events import Origin

OWNER = "example-owner"
HANDLE = "example-owner@example.com"
CODE = "4827"
DOOR_A = T.Target(key="example-door-1", service_type=T.CLOSABLE, service_name="example door")


class Executor:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, action: T.ApprovedAction) -> T.SetResult:
        self.calls += 1
        return T.SetResult(T.SetStatus.DONE, line="Done.", readback=1)


class Audit:
    def __init__(self) -> None:
        self.rows: list[T.AuditEvent] = []

    def append(self, event: T.AuditEvent) -> None:
        self.rows.append(event)


def rig(halted: Callable[[], bool]) -> tuple[TicketBook, ConfirmFlow, Executor, str]:
    audit = Audit()
    book = TicketBook(
        ":memory:", owners={OWNER: HANDLE}, audit=audit, clock=lambda: 1_000.0,
        code_source=lambda: CODE,
    )  # fmt: skip
    exe = Executor()
    flow = ConfirmFlow(
        book, exe, audit, lambda: 1_000.0, mode_source=lambda: T.Mode.PRIVATE, halted=halted
    )
    out = book.propose(
        T.Tier2Request(
            target=DOOR_A,
            characteristic="target_state",
            value=1,
            requester_person_id=OWNER,
            caller=T.Caller.OWNER,
            channel=T.Channel.VOICE,
            origin=Origin.OWNER_VERIFIED,
            mode=T.Mode.PRIVATE,
            owner_intent_matches=True,
        )
    )
    assert out.ticket_id is not None
    return book, flow, exe, out.ticket_id


def _raises() -> bool:
    raise RuntimeError("latch unreadable")


@pytest.mark.asyncio
@pytest.mark.parametrize("halted", [lambda: True, _raises], ids=["set", "unreadable"])
async def test_the_right_code_runs_nothing_while_halted(halted: Callable[[], bool]) -> None:
    book, flow, exe, tid = rig(halted)
    reply = await flow.on_message(HANDLE, f"YES {CODE}")
    assert reply is not None and reply.status is T.SetStatus.DENIED and reply.reason == "halted"
    assert exe.calls == 0
    ticket = book.get(tid)
    assert ticket is not None and ticket.state is TicketState.VOID
    # nothing waits for a later approval: the same code after the halt is gone finds no ticket
    again = await flow.on_message(HANDLE, f"YES {CODE}")
    assert again is not None and again.reason == "no_open_ticket" and exe.calls == 0


@pytest.mark.asyncio
async def test_control_the_same_reply_runs_once_when_not_halted() -> None:
    book, flow, exe, tid = rig(lambda: False)
    reply = await flow.on_message(HANDLE, f"YES {CODE}")
    assert reply is not None and reply.status is T.SetStatus.DONE and exe.calls == 1
    ticket = book.get(tid)
    assert ticket is not None and ticket.state is TicketState.EXECUTED
