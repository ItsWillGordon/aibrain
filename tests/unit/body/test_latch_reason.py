"""The halt latch records who tripped it last, why, a trip number and when; read-only exposure
plus bookkeeping inside the trip.

Covers: HaltLatch fields per trip, a re-trip while halted moves to the latest trip and bumps
`seq`, the clear rules and `seq` survive a resume, a raising clock or a junk origin never keeps the
latch from being set, the BridgeBodyPort's STOP records the caller's origin for every kind of stop
producer, the latch is set with its new fields BEFORE the link STOP goes out and
BridgeBodyPort.stop has exactly one await (nothing new on the stop path), and the api_state
`latch` object holds ids and enum values only.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest

from aibrain.body import governor_rules as gr
from aibrain.body.fake import FakeBodyPort
from aibrain.body.port import latch_api
from aibrain.core.events import Origin
from tests.unit.body.test_port import OWNER, make

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]

_MS = 1_000_000
LATCH_KEYS = {"halted", "reason", "origin", "seq", "age_ms"}
ORIGIN_VALUES = {o.value for o in Origin}


def _stop_origins() -> list[tuple[str, str, Origin]]:
    """(case, reason, origin) as the kinds of stop producer pass them to BodyPort.stop."""
    return [
        ("voice_conversation", "voice", Origin.SYSTEM),
        ("voice_emergency", "emergency", Origin.SYSTEM),
        ("console_emergency", "emergency", Origin.SYSTEM),
        ("emergency_fire", "emergency_stop", Origin.SYSTEM),  # Reflexes.sync_emergency
        ("message", "message", Origin.MESSAGE_ALLOWLISTED),
        ("tool", "tool_stop", Origin.OWNER_VERIFIED),
        ("veto_lease", "preempted:lease_lost", Origin.SYSTEM),
        ("stale", "stale_telemetry", Origin.SYSTEM),  # Reflexes.check_telemetry
    ]


# ---- HaltLatch ----------


def test_boot_latch_is_halted_with_no_trip_recorded() -> None:
    v = gr.HaltLatch(now_ns=lambda: 5).snapshot()
    assert v == gr.LatchView(halted=True, reason="boot", origin=None, seq=0, tripped_ns=None)
    off = gr.HaltLatch(False).snapshot()
    assert off == gr.LatchView(halted=False, reason="", origin=None, seq=0, tripped_ns=None)


def test_a_trip_records_reason_origin_seq_and_time() -> None:
    now = [100]
    latch = gr.HaltLatch(False, now_ns=lambda: now[0])
    latch.trip("mcp_stop", Origin.OWNER_VERIFIED)
    assert latch.snapshot() == gr.LatchView(True, "mcp_stop", Origin.OWNER_VERIFIED, 1, 100)
    assert latch.halted and latch.reason == "mcp_stop"


def test_a_re_trip_while_halted_moves_to_the_latest_and_bumps_seq() -> None:
    now = [100]
    latch = gr.HaltLatch(False, now_ns=lambda: now[0])
    latch.trip("voice", Origin.SYSTEM)
    now[0] = 250
    latch.trip("mcp_stop", Origin.OWNER_VERIFIED)  # a foreign stop on top of a set latch
    v = latch.snapshot()
    assert (v.halted, v.reason, v.origin, v.seq, v.tripped_ns) == (
        True,
        "mcp_stop",
        Origin.OWNER_VERIFIED,
        2,
        250,
    )
    now[0] = 400
    latch.trip("voice", Origin.SYSTEM)  # the same identity again is still a new, higher seq
    assert latch.snapshot().seq == 3 and latch.snapshot().tripped_ns == 400


@pytest.mark.parametrize("origin", list(Origin))
def test_clear_rules_are_unchanged_and_seq_survives_a_resume(origin: Origin) -> None:
    latch = gr.HaltLatch(False, now_ns=lambda: 7)
    latch.trip("message", Origin.MESSAGE_ALLOWLISTED)
    may = origin in (Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED)
    assert latch.clear(origin) is may
    v = latch.snapshot()
    if may:
        assert v == gr.LatchView(halted=False, reason="", origin=None, seq=1, tripped_ns=None)
    else:
        assert v == gr.LatchView(True, "message", Origin.MESSAGE_ALLOWLISTED, 1, 7)
    # the console rule: SYSTEM only through the owner's console
    assert latch.clear(Origin.SYSTEM, console=True) is True
    assert latch.snapshot().seq == 1 and not latch.halted
    latch.trip("x", Origin.SYSTEM)
    assert latch.snapshot().seq == 2  # never reset by a clear


def test_a_raising_clock_or_a_junk_origin_never_keeps_the_latch_from_being_set() -> None:
    def boom() -> int:
        raise RuntimeError("clock")

    latch = gr.HaltLatch(False, now_ns=boom)
    latch.trip("stop", Origin.SYSTEM)
    assert latch.snapshot() == gr.LatchView(True, "stop", Origin.SYSTEM, 1, None)
    junk: Any = "owner_verified"  # a str is not an Origin: recorded as unknown, never trusted
    latch.trip("stop", junk)
    assert latch.snapshot() == gr.LatchView(True, "stop", None, 2, None)
    assert latch.clear(Origin.OWNER_VERIFIED)


# ---- BridgeBodyPort ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "reason", "origin"), _stop_origins())
async def test_port_stop_records_each_origin(
    tmp_path: Path, case: str, reason: str, origin: Origin
) -> None:
    port, client, _log, clock = make(tmp_path)
    seq0 = port.state().latch
    assert seq0 is not None and not seq0.halted
    t0 = clock.monotonic_ns()
    assert await port.stop(reason, origin=origin)
    v = port.state().latch
    assert v is not None, case
    assert (v.halted, v.reason, v.origin, v.seq, v.tripped_ns) == (
        True,
        reason,
        origin,
        seq0.seq + 1,
        t0,
    )
    clock.advance(0.25)
    api = latch_api(v, port.state().halted, clock.monotonic_ns())
    assert api == {
        "halted": True,
        "reason": reason,
        "origin": origin.value,
        "seq": seq0.seq + 1,
        "age_ms": 250,
    }
    assert client.stops == 1


@pytest.mark.asyncio
async def test_a_later_foreign_stop_is_visible_and_resume_clears(tmp_path: Path) -> None:
    port, _client, _log, clock = make(tmp_path)
    s0 = port.state().latch
    assert s0 is not None
    await port.stop("voice", origin=Origin.SYSTEM)
    clock.advance(0.1)
    await port.stop("mcp_stop", origin=Origin.OWNER_VERIFIED)
    v = port.state().latch
    assert v is not None and (v.reason, v.origin, v.seq) == (
        "mcp_stop",
        Origin.OWNER_VERIFIED,
        s0.seq + 2,
    )
    assert not port.resume(Origin.HEARD_ADDRESSED)  # unchanged: a heard voice never reopens
    assert port.resume(OWNER)
    after = port.state().latch
    assert after == gr.LatchView(False, "", None, s0.seq + 2, None)
    assert latch_api(after, False, clock.monotonic_ns()) == {
        "halted": False,
        "reason": None,
        "origin": None,
        "seq": s0.seq + 2,
        "age_ms": None,
    }


@pytest.mark.asyncio
async def test_the_latch_and_its_fields_are_set_before_the_link_stop(tmp_path: Path) -> None:
    port, client, _log, _clock = make(tmp_path)
    seen: list[gr.LatchView] = []

    async def stop() -> bool:
        seen.append(port._latch.snapshot())  # pyright: ignore[reportPrivateUsage]
        return True

    client.stop = stop  # type: ignore[method-assign]
    await port.stop("mcp_stop", origin=Origin.OWNER_VERIFIED)
    assert len(seen) == 1 and seen[0].halted and seen[0].origin is Origin.OWNER_VERIFIED


class _RaisingLatch(gr.HaltLatch):
    """A latch whose every trip raises (a mutant of the bookkeeping)."""

    def __init__(self) -> None:
        super().__init__(False)
        self.trips = 0

    def trip(self, reason: str, origin: Origin | None = None) -> None:
        self.trips += 1
        raise RuntimeError("trip")


@pytest.mark.asyncio
async def test_a_trip_that_raises_twice_still_sends_the_link_stop(tmp_path: Path) -> None:
    port, client, _log, _clock = make(tmp_path)
    bad = _RaisingLatch()
    port._latch = bad  # pyright: ignore[reportPrivateUsage]
    assert await port.stop("mcp_stop", origin=Origin.OWNER_VERIFIED)
    assert bad.trips == 2 and client.stops == 1


@pytest.mark.asyncio
async def test_state_halted_and_latch_halted_come_from_one_snapshot(tmp_path: Path) -> None:
    port, _client, _log, clock = make(tmp_path)
    real = port._latch  # pyright: ignore[reportPrivateUsage]

    class _TripOnRead(gr.HaltLatch):
        """Every read (the halted flag or a snapshot) is followed at once by a trip, as another
        thread's STOP could land between two separate reads."""

        def snapshot(self) -> gr.LatchView:
            v = real.snapshot()
            real.trip("mcp_stop", Origin.OWNER_VERIFIED)
            return v

        @property
        def halted(self) -> bool:
            h = real.halted
            real.trip("mcp_stop", Origin.OWNER_VERIFIED)
            return h

    port._latch = _TripOnRead(False)  # pyright: ignore[reportPrivateUsage]
    st = port.state()  # two separate reads would give halted False and latch.halted True
    assert st.latch is not None and st.halted is st.latch.halted is False
    assert real.halted  # the trip landed after the one read: still one answer in the state
    st2 = port.state()
    assert st2.latch is not None and st2.halted is st2.latch.halted is True
    api = latch_api(st2.latch, st2.halted, clock.monotonic_ns())
    assert api["halted"] is st2.halted


@pytest.mark.asyncio
async def test_a_raising_clock_still_halts_and_still_sends_the_stop(tmp_path: Path) -> None:
    port, client, _log, clock = make(tmp_path)

    def boom() -> int:
        raise RuntimeError("clock")

    clock.monotonic_ns = boom  # type: ignore[method-assign]
    assert await port.stop("message", origin=Origin.MESSAGE_ALLOWLISTED)
    assert port.halted and client.stops == 1
    v = port._latch.snapshot()  # pyright: ignore[reportPrivateUsage]
    assert (v.reason, v.origin, v.tripped_ns) == ("message", Origin.MESSAGE_ALLOWLISTED, None)


def _func(tree: ast.Module, cls: str, name: str) -> ast.AsyncFunctionDef | ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, (ast.AsyncFunctionDef, ast.FunctionDef)) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found")


def test_no_new_await_on_the_stop_path() -> None:
    """BridgeBodyPort.stop keeps its single await (the link STOP), after the latch trip;
    HaltLatch.trip stays synchronous."""
    src = (ROOT / "src" / "aibrain" / "body" / "port.py").read_text(encoding="utf-8")
    stop = _func(ast.parse(src), "BridgeBodyPort", "stop")
    awaits = [n for n in ast.walk(stop) if isinstance(n, ast.Await)]
    assert len(awaits) == 1
    trips = [
        n
        for n in ast.walk(stop)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "trip"
    ]
    assert trips and all(t.lineno < awaits[0].lineno for t in trips)
    rules = (ROOT / "src" / "aibrain" / "body" / "governor_rules.py").read_text(encoding="utf-8")
    trip = _func(ast.parse(rules), "HaltLatch", "trip")
    assert isinstance(trip, ast.FunctionDef)
    assert not [n for n in ast.walk(trip) if isinstance(n, ast.Await)]


# ---- FakeBodyPort (the core's test double keeps parity) ----------


def test_fake_body_records_the_origin_too() -> None:
    body = FakeBodyPort()
    asyncio.run(body.stop("call_stop", origin=Origin.MESSAGE_ALLOWLISTED))
    v = body.state().latch
    assert v is not None and (v.halted, v.reason, v.origin, v.seq) == (
        True,
        "call_stop",
        Origin.MESSAGE_ALLOWLISTED,
        1,
    )


# ---- api_state shape ----------


def test_latch_api_holds_ids_and_enum_values_only() -> None:
    weird = gr.LatchView(True, "a b/c\n" + "x" * 90, Origin.HEARD_ADDRESSED, 3, 10 * _MS)
    out = latch_api(weird, True, 9 * _MS)  # a clock behind the stamp never gives a negative age
    assert set(out) == LATCH_KEYS
    assert out["reason"] == "a_b_c_" + "x" * 58 and len(out["reason"]) == 64
    assert out["origin"] in ORIGIN_VALUES and out["age_ms"] == 0 and out["seq"] == 3
    boot = latch_api(gr.HaltLatch().snapshot(), True, 0)
    assert boot == {"halted": True, "reason": "boot", "origin": None, "seq": 0, "age_ms": None}
    none = latch_api(None, True, 0)
    assert none == {"halted": True, "reason": None, "origin": None, "seq": None, "age_ms": None}
    for value in (out, boot, none):
        assert all(v is None or isinstance(v, (bool, int, str)) for v in value.values())
