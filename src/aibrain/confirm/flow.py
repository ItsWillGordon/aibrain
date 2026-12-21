"""The Tier-2 confirmation flow, the ONLY holder of a Tier2Executor.

Two approval paths, both decided by code; the LLM never sees or emits an approval:
(a) a message `YES <code>` (pattern `^\\s*yes\\s+(\\d{4})\\s*$`, case-insensitive, ASCII digits)
    from the same allow-listed owner handle the prompt went to; three wrong codes void the ticket.
(b) in person: the utterance's origin is OWNER_VERIFIED (addressed or ambient speech, seen text
    and every other origin never confirm, whatever evidence comes with them) and the requester's
    whole utterance is "yes", "confirm" or "go ahead", with voice_ok within 10 s AND face_ok of
    the same owner within `face_max_age_s` (default 20 s), no unknown person present and mode
    PRIVATE. Voice alone never suffices; face alone never suffices. Ages are judged on the
    injected clock: the evidence carries the time it was taken (`at`), a record older than
    `EVIDENCE_MAX_LAG_S` or from the future is refused, and the voice must have been heard
    after the ticket was created (a "yes" from before the question confirms nothing).
On approval the stored action is re-checked (state and hash) and executed exactly once; expired,
mismatched and repeated approvals are discarded. `stop()` voids every open ticket. Every decision
appends an AuditEvent (no utterance text: a sha256 of it at most).

(c) close now: closing should not need a second confirmation. `close_now` runs a close
    at once ONLY when `close_now_refusal` finds nothing: caller OWNER (the deterministic
    parse of the owner's own words), channel and origin paired as voice + OWNER_VERIFIED, message
    + MESSAGE_ALLOWLISTED or console + OWNER_VERIFIED, the target named by the owner
    (owner_intent_matches), an owner requester, mode PRIVATE (the request's and the live mode),
    and the exact close value of a close-only target (tickets.is_close_value). Anything else
    (open, any other characteristic or class, a model, a rule, a guest, an unknown voice,
    ambient or seen text, public mode) is not for this entry and goes down the unchanged ticket
    path. The action still goes through `TicketBook.propose` (every refusal, the rate limit and
    the cooldown kept) and is confirmed by code at once; the halt source (EMERGENCY STOP) refuses
    it (with no halt source or no live mode source wired, nothing runs at once), `stop()` voids
    it before it runs, a request older than `CLOSE_NOW_MAX_AGE_S` is void, and the executor runs
    it exactly once. Audited.
(d) EMERGENCY STOP on the approval path: an approval (message code or in person) is refused
    while the halt latch is set or unreadable, checked before the ticket is confirmed and again
    right before the executor is claimed; every open ticket is voided and the refusal audited
    "halted". Nothing runs and nothing waits for a later approval.
(e) Nothing is approved blind: a flow built with no halt source or no live mode source refuses
    every approval (`no_halt_source`, `no_mode_source`). The default is to refuse.

`request()` is the one entry for a new Tier-2 request: a close the owner asked for runs at once
through (c), everything else becomes a ticket.

The voice and face evidence comes from an identity service that is not published here;
`Tier2Evidence` is the plain record the flow consumes, and the tests build it by hand.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from aibrain.confirm.tickets import Ticket, TicketBook, TicketState, action_phrase, is_close_value
from aibrain.confirm.types import (
    AuditEvent,
    AuditSink,
    Caller,
    Channel,
    Clock,
    Mode,
    SetResult,
    SetStatus,
    Tier,
    Tier2Executor,
    Tier2Request,
)
from aibrain.core.events import Origin

APPROVAL_WORDS = frozenset({"yes", "confirm", "go ahead"})
DECLINE_WORDS = frozenset({"no"})
FAILED_LINE = "That didn't work."
DECLINED_LINE = "All right. I won't."
VOICE_MAX_AGE_S = 10.0
FACE_MAX_AGE_S = 20.0

CLOSE_NOW_REASON = "close_now"
CLOSE_NOW_LINE = "I'll {action} now."
HALTED_LINE = "Everything is stopped, so I left it alone."
CLOSE_NOW_MAX_AGE_S = 10.0
EVIDENCE_MAX_LAG_S = 2.0  # an evidence record older than this (on the flow's clock) is refused
# (channel, origin) pairs that carry the owner's own words: verified voice, the allow-listed
# message handle, the console. MCP never (a model request), and no other origin (taint).
CLOSE_NOW_SOURCES: frozenset[tuple[Channel, Origin]] = frozenset(
    {
        (Channel.VOICE, Origin.OWNER_VERIFIED),
        (Channel.MESSAGE, Origin.MESSAGE_ALLOWLISTED),
        (Channel.CONSOLE, Origin.OWNER_VERIFIED),
    }
)

REPLY_RE = re.compile(r"^\s*yes\s+(\d{4})\s*$", re.IGNORECASE | re.ASCII)
_DECLINE_RE = re.compile(r"^\s*no\s*$", re.IGNORECASE | re.ASCII)
_STRIP = re.compile(r"[.!,]")
_MAX_UTTERANCE = 64


@dataclass(frozen=True)
class Tier2Evidence:
    """What the identity service reports about who is speaking and who is seen."""

    voice_ok: bool  # strict owner voice threshold
    face_ok: bool
    same_person: bool  # voice and face belong to the same owner
    voice_age_s: float  # how long before `at` the voice was heard
    face_age_s: float  # how long before `at` the face was seen
    unknown_present: bool
    mode: Mode
    at: float  # when this record was taken, on the same clock the flow uses


def normalize_utterance(text: str) -> str:
    """Casefold, drop . ! and commas, collapse whitespace. A question mark is kept (not a yes)."""
    if len(text) > _MAX_UTTERANCE:
        return ""
    return " ".join(_STRIP.sub(" ", text.casefold()).split())


def is_approval(transcript: str) -> bool:
    """The whole utterance is an approval word; 'yes but not now', 'yes please stop' are not."""
    return normalize_utterance(transcript) in APPROVAL_WORDS


def is_decline(transcript: str) -> bool:
    return normalize_utterance(transcript) in DECLINE_WORDS


def evidence_failure(
    ev: Tier2Evidence,
    *,
    now: float | None = None,
    not_before: float | None = None,
    voice_max_age_s: float = VOICE_MAX_AGE_S,
    face_max_age_s: float = FACE_MAX_AGE_S,
) -> str | None:
    """None when the in-person evidence is enough; otherwise the reason it is not.

    With `now` (the flow always passes it) the record itself must be fresh on that clock and the
    ages count up to `now`, not to when the record was taken. With `not_before` (the ticket's
    creation time) the voice must have been heard at or after it."""
    lag = 0.0
    if now is not None:
        lag = now - ev.at
        if not 0.0 <= lag <= EVIDENCE_MAX_LAG_S:  # also refuses NaN and a record from the future
            return "evidence_stale"
    if ev.mode is not Mode.PRIVATE:
        return "public_mode"
    if ev.unknown_present:
        return "unknown_present"
    if not ev.voice_ok:
        return "no_voice"
    if not ev.face_ok:
        return "no_face"
    if not ev.same_person:
        return "not_same_person"
    if not (ev.voice_age_s >= 0.0 and ev.voice_age_s + lag <= voice_max_age_s):
        return "voice_stale"
    if not (ev.face_age_s >= 0.0 and ev.face_age_s + lag <= face_max_age_s):
        return "face_stale"
    if not_before is not None and not ev.at - ev.voice_age_s >= not_before:
        return "voice_before_ticket"
    return None


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ConfirmFlow:
    def __init__(
        self,
        book: TicketBook,
        executor: Tier2Executor,
        audit: AuditSink,
        clock: Clock,
        *,
        mode_source: Callable[[], Mode] | None = None,
        voice_max_age_s: float = VOICE_MAX_AGE_S,
        face_max_age_s: float = FACE_MAX_AGE_S,
        halted: Callable[[], bool] | None = None,
    ) -> None:
        self._book = book
        self._executor = executor
        self._audit = audit
        self._clock = clock
        self._mode_source = mode_source  # live privacy mode for the message path
        self._voice_max = voice_max_age_s
        self._face_max = face_max_age_s
        self._halted = halted  # EMERGENCY STOP latch
        self._close_now_ids: set[str] = set()  # tickets begun by close_now, not yet run

    # ---- (a) message ---------------------------------------------------------------------------
    async def on_message(self, sender_handle: str, text: str) -> SetResult | None:
        """None when the text is not a reply for this flow (ordinary message data)."""
        m = REPLY_RE.match(text)
        declined = m is None and _DECLINE_RE.match(text) is not None
        if m is None and not declined:
            return None
        now = self._clock()
        self._book.sweep(now)
        mode = self._read_mode()
        mode_s = mode.value if mode is not None else "unknown"
        person = self._book.owner_for_handle(sender_handle)
        if person is None:
            return self._reject(now, None, "message", mode_s, "sender_not_owner", text)
        tickets = self._book.open_tickets(handle=sender_handle)
        if not tickets:
            return self._reject(now, person, "message", mode_s, "no_open_ticket", text)
        if declined:
            for t in tickets:
                self._book.deny(t.id, channel="message", mode=mode_s)
            return SetResult(SetStatus.DENIED, reason="declined", line=DECLINED_LINE)
        unwired = self._unwired()
        if unwired is not None:
            return self._reject(now, person, "message", mode_s, unwired, text)
        if mode is not Mode.PRIVATE and not self._book.config.message_in_public_mode:
            return self._reject(now, person, "message", mode_s, "public_mode", text)
        code = m.group(1) if m is not None else ""
        hit = [t for t in tickets if self._book.code_matches(t, code)]
        if len(hit) != 1:
            for t in tickets:
                self._book.record_wrong_code(t.id, channel="message", mode=mode_s)
            return self._reject(now, person, "message", mode_s, "wrong_code", text)
        return await self._approve(hit[0], now, "message", mode_s)

    # ---- (b) in person --------------------------------------------------------------------------
    async def on_in_person(
        self, person_id: str | None, transcript: str, evidence: Tier2Evidence, origin: Origin
    ) -> SetResult | None:
        """None when the utterance is neither an approval nor a decline.

        `origin` is the taint of THIS utterance, set by the code that heard it. Only
        OWNER_VERIFIED goes any further: a "yes" that was merely heard (addressed or ambient),
        read by the camera or sent by anyone else is refused before the evidence is looked at,
        and it changes no ticket."""
        approve = is_approval(transcript)
        if not approve and not is_decline(transcript):
            return None
        now = self._clock()
        self._book.sweep(now)
        mode_s = evidence.mode.value
        if origin is not Origin.OWNER_VERIFIED:
            return self._reject(now, person_id, "voice", mode_s, "origin", transcript)
        if not self._book.is_owner(person_id):
            return self._reject(now, person_id, "voice", mode_s, "not_owner", transcript)
        tickets = self._book.open_tickets(requester=person_id)
        if not tickets:
            return self._reject(now, person_id, "voice", mode_s, "no_open_ticket", transcript)
        failure = evidence_failure(
            evidence,
            now=now,
            not_before=min(t.created for t in tickets),
            voice_max_age_s=self._voice_max,
            face_max_age_s=self._face_max,
        )
        if failure is not None:
            return self._reject(now, person_id, "voice", mode_s, failure, transcript)
        if not approve:
            for t in tickets:
                self._book.deny(t.id, channel="voice", mode=mode_s)
            return SetResult(SetStatus.DENIED, reason="declined", line=DECLINED_LINE)
        if len(tickets) != 1:
            return self._reject(now, person_id, "voice", mode_s, "ambiguous", transcript)
        unwired = self._unwired()
        if unwired is not None:
            return self._reject(now, person_id, "voice", mode_s, unwired, transcript)
        if not self._live_private():
            return self._reject(now, person_id, "voice", mode_s, "public_mode", transcript)
        return await self._approve(tickets[0], now, "voice", mode_s)

    # ---- (c) close now ---------------------------------------------------------------------------
    def _is_halted(self) -> bool:
        if self._halted is None:  # no halt source wired: fails closed
            return True
        try:
            return bool(self._halted())
        except Exception:  # a broken halt source fails closed
            return True

    def _live_private(self) -> bool:
        if self._mode_source is None:  # no live mode source: not private
            return False
        try:
            return self._mode_source() is Mode.PRIVATE
        except Exception:  # an unreadable mode is not private
            return False

    def _read_mode(self) -> Mode | None:
        """The live mode, or None when no source is wired or it cannot be read."""
        if self._mode_source is None:
            return None
        try:
            return self._mode_source()
        except Exception:  # an unreadable mode is unknown, and unknown is never private
            return None

    def _unwired(self) -> str | None:
        """Why this flow may not approve anything at all: a source it needs was never wired."""
        if self._halted is None:
            return "no_halt_source"
        if self._mode_source is None:
            return "no_mode_source"
        return None

    # ---- the one entry for a new request ------------------------------------------------------
    async def request(self, request: Tier2Request) -> SetResult:
        """A new Tier-2 request: a close the owner asked for in their own words runs at once
        (`close_now`); everything else goes to `TicketBook.propose` and waits for a confirmation.

        The private project makes this same two-way choice in its service wiring, which is not
        published; this method was written for this repo so the choice is in one tested place."""
        if self.close_now_refusal(request) is not None:
            return self._book.propose(request)
        return await self.close_now(request)

    def close_now_refusal(self, request: Tier2Request) -> str | None:
        """None when `request` is a close the owner asked for in their own words (it runs
        at once); otherwise why it is not (it then belongs to the ticket path). Pure: no audit."""
        if request.caller is not Caller.OWNER:
            return "caller"
        if (request.channel, request.origin) not in CLOSE_NOW_SOURCES:
            return "origin"
        if not request.owner_intent_matches:
            return "not_named"
        if not self._book.is_owner(request.requester_person_id):
            return "requester"
        if not is_close_value(request.target.service_type, request.characteristic, request.value):
            return "not_close"
        if request.mode is not Mode.PRIVATE or not self._live_private():
            return "public_mode"
        if self._halted is None:  # no EMERGENCY STOP latch wired: the ticket path, never at once
            return "no_halt_source"
        return None

    def begin_close_now(self, request: Tier2Request) -> SetResult:
        """The synchronous half: refusals, the halt latch and the ticket rules (rate limit,
        cooldown) first, then the ticket is confirmed by code at once. NEEDS_CONFIRM with reason
        `close_now` means accepted and about to run (no prompt: nothing is asked of the owner)."""
        now = self._clock()
        channel, mode = request.channel.value, request.mode.value
        person = request.requester_person_id
        refusal = self.close_now_refusal(request)
        if refusal is not None:
            return self._reject(now, person, channel, mode, f"not_close_now:{refusal}", None)
        if self._is_halted():
            self._reject(now, person, channel, mode, "halted", None)
            return SetResult(SetStatus.DENIED, reason="halted", line=HALTED_LINE)
        proposed = self._book.propose(request)  # refusals are audited by the book
        if proposed.status is not SetStatus.NEEDS_CONFIRM or proposed.ticket_id is None:
            return SetResult(proposed.status, reason=proposed.reason, line=proposed.line)
        tid = proposed.ticket_id
        if self._book.confirm(tid, now, channel=channel, mode=mode) is None:
            self._book.void(tid, "close_now_unconfirmed", channel=channel, mode=mode)
            return self._reject(now, person, channel, mode, "stale_ticket", None)
        self._close_now_ids.add(tid)
        self._audit.append(
            AuditEvent(
                ts=now,
                actor_person=person,
                channel=channel,
                mode=mode,
                alias=request.target.alias,
                target_key=request.target.key,
                char=request.characteristic,
                old_value=None,
                new_value=request.value,
                tier=int(Tier.TIER2),
                decision="confirmed",
                ticket_id=tid,
                source_utterance_hash=request.utterance_hash,
                result=CLOSE_NOW_REASON,
                caller=request.caller.value,
                origin=request.origin.name,
            )
        )
        action = action_phrase(request.target, request.characteristic, request.value)
        return SetResult(
            SetStatus.NEEDS_CONFIRM,
            reason=CLOSE_NOW_REASON,
            ticket_id=tid,
            line=CLOSE_NOW_LINE.format(action=action),
        )

    async def finish_close_now(self, ticket_id: str) -> SetResult:
        """The asynchronous half: runs a ticket `begin_close_now` confirmed, exactly once, unless
        a STOP voided it, the halt latch is set, the mode turned public or it is stale."""
        now = self._clock()
        if ticket_id not in self._close_now_ids:
            return self._reject(now, None, "close_now", "unknown", "not_close_now_ticket", None)
        self._close_now_ids.discard(ticket_id)
        self._book.sweep(now)
        t = self._book.get(ticket_id)
        if t is None or t.state is not TicketState.CONFIRMED:
            return self._reject(now, None, "close_now", "unknown", "voided", None)
        channel, mode = t.channel.value, t.mode_at_creation.value
        person = t.requester_person_id
        why: str | None = None
        if self._is_halted():
            why = "halted"
        elif not self._live_private():
            why = "public_mode"
        elif not 0.0 <= now - t.created <= CLOSE_NOW_MAX_AGE_S:
            why = "stale_request"
        if why is not None:
            self._book.void(ticket_id, why, channel=channel, mode=mode)
            line = HALTED_LINE if why == "halted" else None
            self._reject(now, person, channel, mode, why, None)
            return SetResult(SetStatus.DENIED, reason=why, line=line)
        return await self._run(t, now, channel, mode)

    async def close_now(self, request: Tier2Request) -> SetResult:
        """Both halves in one await (for an async caller): the owner's close, at once."""
        started = self.begin_close_now(request)
        if started.reason != CLOSE_NOW_REASON or started.ticket_id is None:
            return started
        return await self.finish_close_now(started.ticket_id)

    # ---- stop -----------------------------------------------------------------------------------
    def stop(self, reason: str = "stop") -> list[str]:
        """'Stop' or 'cancel': every open ticket is voided (a begun close-now included)."""
        return self._book.void_all(reason)

    # ---- shared ---------------------------------------------------------------------------------
    def _approval_halted(self) -> bool:
        """The approval path's halt check: an EMERGENCY STOP latch that is set, that raises, or
        that was never wired refuses (the default is to refuse)."""
        if self._halted is None:
            return True
        try:
            return bool(self._halted())
        except Exception:  # a broken halt source fails closed
            return True

    def _refuse_halted(self, now: float, person: str | None, channel: str, mode: str) -> SetResult:
        """While halted no approval runs: every open ticket is voided (EMERGENCY STOP semantics)."""
        self._book.void_all("halted")
        self._reject(now, person, channel, mode, "halted", None)
        return SetResult(SetStatus.DENIED, reason="halted", line=HALTED_LINE)

    async def _approve(self, ticket: Ticket, now: float, channel: str, mode: str) -> SetResult:
        unwired = self._unwired()
        if unwired is not None:  # callers check this first; kept here so no path can skip it
            return self._reject(now, ticket.requester_person_id, channel, mode, unwired, None)
        if self._approval_halted():
            return self._refuse_halted(now, ticket.requester_person_id, channel, mode)
        confirmed = self._book.confirm(ticket.id, now, channel=channel, mode=mode)
        if confirmed is None:
            return self._reject(
                now, ticket.requester_person_id, channel, mode, "stale_ticket", None
            )
        return await self._run(confirmed, now, channel, mode)

    async def _run(self, confirmed: Ticket, now: float, channel: str, mode: str) -> SetResult:
        if self._approval_halted():  # re-read right before the executor is claimed
            return self._refuse_halted(now, confirmed.requester_person_id, channel, mode)
        action = self._book.begin_execution(confirmed.id)
        if action is None:
            return self._reject(
                now, confirmed.requester_person_id, channel, mode, "hash_mismatch", None
            )
        try:
            result = await self._executor.execute(action)
        except Exception as exc:  # the executor's failure is reported, never retried
            result = SetResult(
                SetStatus.FAILED, reason=f"executor:{type(exc).__name__}", line=FAILED_LINE
            )
        self._book.record_result(confirmed.id, result, channel=channel, mode=mode)
        return result

    def _reject(
        self,
        now: float,
        person: str | None,
        channel: str,
        mode: str,
        reason: str,
        text: str | None,
    ) -> SetResult:
        self._audit.append(
            AuditEvent(
                ts=now,
                actor_person=person,
                channel=channel,
                mode=mode,
                alias=None,
                target_key=None,
                char=None,
                old_value=None,
                new_value=None,
                tier=int(Tier.TIER2),
                decision="denied",
                source_utterance_hash=None if text is None else _hash_text(text),
                result=reason,
            )
        )
        return SetResult(SetStatus.DENIED, reason=reason)
