"""Shared types of the Tier-2 confirmation path (the contract between tickets and the flow).

An action has a tier. Tier 1 runs when asked by a trusted origin; Tier 2 (anything that could
matter if a model or a stranger triggered it) needs a confirmation ticket first. Targets of the
close-only class can be closed and nothing else: `CLOSE_ONLY_TARGETS` holds the ONLY writable
value of the class's characteristic, and no open value is defined anywhere, by construction.

A target is generic here: a key, a service class and a name. What carries an approved action out
(an external device controller, say) sits behind `Tier2Executor` and is not part of this repo.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from aibrain.core.events import Origin

Clock = Callable[[], float]
Scalar = bool | int | float | str


class Tier(enum.IntEnum):
    READ_ONLY = 0
    TIER1 = 1
    TIER2 = 2


# The one service class that is close only.
CLOSABLE = "closable"

# (service class, target characteristic) -> the one value that may be written: closed.
CLOSE_ONLY_TARGETS: Mapping[tuple[str, str], int] = {
    (CLOSABLE, "target_state"): 1,  # closed
}
CLOSE_ONLY_SERVICES: frozenset[str] = frozenset(s for s, _ in CLOSE_ONLY_TARGETS)

CANT_OPEN_LINE = "I can't open that. It stays with you."
ASK_DIRECTLY_LINE = "If you want that, please ask me directly."


class Caller(enum.Enum):
    """Who asks for the action (the local LLM lane can never reach Tier 2)."""

    OWNER = "owner"  # deterministic parse of the owner's own words (intent sentences, console)
    LOCAL_LLM = "local_llm"
    HOSTED_MODEL = "hosted_model"
    BRAIN = "brain"
    RULE = "rule"  # an owner-created rule or timer


class Channel(enum.Enum):
    VOICE = "voice"
    MESSAGE = "message"
    CONSOLE = "console"
    MCP = "mcp"


class Mode(enum.Enum):
    PRIVATE = "private"
    PUBLIC = "public"


@dataclass(frozen=True)
class Target:
    """The thing an action is aimed at."""

    key: str  # a stable id, never a display name
    service_type: str
    service_name: str
    alias: str | None = None


class SetStatus(enum.Enum):
    DONE = "done"
    NEEDS_CONFIRM = "needs_confirm"
    DENIED = "denied"
    FAILED = "failed"


@dataclass(frozen=True)
class SetResult:
    status: SetStatus
    reason: str | None = None
    ticket_id: str | None = None
    prompt: str | None = None  # templated by code, never model text
    line: str | None = None  # what the robot says (templated)
    readback: Scalar | None = None  # the state read after the write, when the target reports it


@dataclass(frozen=True)
class Tier2Request:
    """A Tier-2 action asked for; tickets.py decides whether a ticket may exist."""

    target: Target
    characteristic: str
    value: Scalar
    requester_person_id: str | None
    caller: Caller
    channel: Channel
    origin: Origin
    mode: Mode
    owner_intent_matches: bool  # the owner's own parsed words name this target and action
    utterance_hash: str | None = None


@dataclass(frozen=True)
class ApprovedAction:
    ticket_id: str
    target: Target
    characteristic: str
    value: Scalar
    action_hash: str


@dataclass(frozen=True)
class AuditEvent:
    """One audit row. No utterance text: a hash of it at most."""

    ts: float
    actor_person: str | None
    channel: str
    mode: str
    alias: str | None
    target_key: str | None
    char: str | None
    old_value: Scalar | None
    new_value: Scalar | None
    tier: int | None
    decision: str  # done | denied | needs_confirm | confirmed | expired | void | failed
    ticket_id: str | None = None
    model: str | None = None
    source_utterance_hash: str | None = None
    result: str | None = None
    latency_ms: float | None = None
    error: str | None = None
    caller: str | None = None  # Caller value: who asked
    origin: str | None = None  # Origin name: the trigger


class TicketIssuer(Protocol):
    """The single Tier-2 authority (tickets.py / flow.py)."""

    def propose(self, request: Tier2Request) -> SetResult: ...


class Tier2Executor(Protocol):
    """Runs one approved Tier-2 action exactly. Only the confirm flow may hold one."""

    async def execute(self, action: ApprovedAction) -> SetResult: ...


class AuditSink(Protocol):
    def append(self, event: AuditEvent) -> None: ...
