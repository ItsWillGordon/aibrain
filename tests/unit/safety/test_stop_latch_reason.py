"""The halt latch's trip record is bookkeeping that can never weaken a STOP and never hides a
later one. Every trip sets halted first and bumps `seq`; a re-trip while halted moves reason and
origin to the latest trip; no clear resets `seq`; a clock that raises or a junk origin never keeps
the latch from being set. Explicit switch over every Origin for the clear rule (only
OWNER_VERIFIED, MESSAGE_ALLOWLISTED, or SYSTEM through the owner's console). Protected directory:
add, never weaken.
"""

from __future__ import annotations

from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.core.events import Origin

pytestmark = [pytest.mark.unit, pytest.mark.safety]

_MAY_CLEAR = {
    Origin.OWNER_VERIFIED: True,
    Origin.MESSAGE_ALLOWLISTED: True,
    Origin.HEARD_ADDRESSED: False,
    Origin.HEARD_AMBIENT: False,
    Origin.SEEN_TEXT: False,
    Origin.MESSAGE_OTHER: False,
    Origin.SYSTEM: False,  # only through the owner's console
}


def test_every_origin_is_in_the_switch() -> None:
    assert set(_MAY_CLEAR) == set(Origin)


@pytest.mark.parametrize("first", list(Origin))
@pytest.mark.parametrize("later", list(Origin))
def test_a_re_trip_by_any_origin_is_always_visible(first: Origin, later: Origin) -> None:
    now = [10]
    latch = gr.HaltLatch(False, now_ns=lambda: now[0])
    latch.trip("first", first)
    a = latch.snapshot()
    now[0] = 20
    latch.trip("later", later)
    b = latch.snapshot()
    assert a.halted and b.halted
    assert b.seq == a.seq + 1
    assert (b.reason, b.origin, b.tripped_ns) == ("later", later, 20)


@pytest.mark.parametrize("origin", list(Origin))
def test_the_clear_rule_is_unchanged_and_never_resets_seq(origin: Origin) -> None:
    latch = gr.HaltLatch(False, now_ns=lambda: 1)
    latch.trip("stop", Origin.SYSTEM)
    assert latch.clear(origin) is _MAY_CLEAR[origin]
    assert latch.halted is not _MAY_CLEAR[origin]
    assert latch.snapshot().seq == 1
    console = latch.clear(origin, console=True)
    assert console is (_MAY_CLEAR[origin] or origin is Origin.SYSTEM)
    latch.trip("stop", origin)
    assert latch.halted and latch.snapshot().seq == 2


def test_bookkeeping_failures_never_keep_the_latch_from_being_set() -> None:
    def boom() -> int:
        raise RuntimeError("clock")

    latch = gr.HaltLatch(False, now_ns=boom)
    junk: Any = object()
    latch.trip("stop", junk)
    v = latch.snapshot()
    assert v.halted and v.seq == 1 and v.origin is None and v.tripped_ns is None
