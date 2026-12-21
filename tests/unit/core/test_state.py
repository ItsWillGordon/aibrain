import itertools

import pytest

from aibrain.core.state import (
    EDGES,
    ON_DOCK_EVENTS,
    IllegalTransition,
    SessionEvent,
    SessionMachine,
    SessionState,
)

pytestmark = pytest.mark.unit

ALL = list(itertools.product(SessionState, SessionEvent))


def test_starts_halted() -> None:
    assert SessionMachine().state is SessionState.HALTED


@pytest.mark.parametrize(("state", "event"), [k for k in ALL if k in EDGES])
def test_legal_edges(state: SessionState, event: SessionEvent) -> None:
    m = SessionMachine()
    m._state = state
    assert m.transition(event, docked=False) is EDGES[(state, event)]
    assert m.state is EDGES[(state, event)]


@pytest.mark.parametrize(("state", "event"), [k for k in ALL if k in EDGES])
def test_legal_edges_on_dock(state: SessionState, event: SessionEvent) -> None:
    m = SessionMachine()
    m._state = state
    want = SessionState.IDLE_DOCKED if event in ON_DOCK_EVENTS else EDGES[(state, event)]
    assert m.transition(event, docked=True) is want
    assert m.state is want


@pytest.mark.parametrize("docked", [False, True])
@pytest.mark.parametrize(("state", "event"), [k for k in ALL if k not in EDGES])
def test_illegal_edges(state: SessionState, event: SessionEvent, docked: bool) -> None:
    m = SessionMachine()
    m._state = state
    with pytest.raises(IllegalTransition):
        m.transition(event, docked=docked)
    assert m.state is state  # unchanged


def test_docked_is_keyword_required() -> None:
    m = SessionMachine()
    with pytest.raises(TypeError):
        m.transition(SessionEvent.RESUME)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        m.transition(SessionEvent.RESUME, True)  # type: ignore[misc]
    assert m.state is SessionState.HALTED


def test_exact_edge_table() -> None:
    assert len(EDGES) == 11
    assert ON_DOCK_EVENTS == frozenset({SessionEvent.RESUME, SessionEvent.DOCK})
    assert EDGES[(SessionState.HALTED, SessionEvent.RESUME)] is SessionState.ENGAGED
    assert (SessionState.HALTED, SessionEvent.DOCK) not in EDGES  # HALTED blocks DOCK until RESUME
    assert EDGES[(SessionState.IDLE_DOCKED, SessionEvent.DOCK)] is SessionState.DOCKING
    assert EDGES[(SessionState.ENGAGED, SessionEvent.DOCK)] is SessionState.DOCKING
    assert EDGES[(SessionState.ENGAGED, SessionEvent.DOCKED)] is SessionState.IDLE_DOCKED
    assert {e for (s, e) in EDGES if s is SessionState.DOCKING} == {
        SessionEvent.DOCKED,
        SessionEvent.DOCK_FAILED,
        SessionEvent.STOP,
    }
    assert {e for (s, e) in EDGES if s is SessionState.IDLE_DOCKED} == {
        SessionEvent.STOP,
        SessionEvent.ENGAGE,
        SessionEvent.DOCK,
    }
    assert {e for (s, e) in EDGES if s is SessionState.ENGAGED} == {
        SessionEvent.STOP,
        SessionEvent.DOCK,
        SessionEvent.DOCKED,
    }
    # nothing but RESUME leaves HALTED, and STOP reaches HALTED from every state
    assert {e for (s, e) in EDGES if s is SessionState.HALTED} == {
        SessionEvent.RESUME,
        SessionEvent.STOP,
    }
    assert all(EDGES[(s, SessionEvent.STOP)] is SessionState.HALTED for s in SessionState)
    # no inactivity/timer edge: only these six events exist and none is a timeout
    assert {e.value for e in SessionEvent} == {
        "stop",
        "resume",
        "engage",
        "dock",
        "docked",
        "dock_failed",
    }


def test_stop_while_engaged_resume_off_dock_then_dock_succeeds() -> None:
    m = SessionMachine()
    m.transition(SessionEvent.RESUME, docked=True)
    assert m.transition(SessionEvent.ENGAGE, docked=True) is SessionState.ENGAGED
    assert m.transition(SessionEvent.STOP, docked=False) is SessionState.HALTED
    with pytest.raises(IllegalTransition):
        m.transition(SessionEvent.DOCK, docked=False)  # HALTED blocks DOCK until RESUME
    with pytest.raises(IllegalTransition):
        m.transition(SessionEvent.DOCK, docked=True)  # also on the dock
    assert m.state is SessionState.HALTED
    assert m.transition(SessionEvent.RESUME, docked=False) is SessionState.ENGAGED
    assert m.transition(SessionEvent.DOCK, docked=False) is SessionState.DOCKING  # low battery
    assert m.transition(SessionEvent.DOCK_FAILED, docked=False) is SessionState.ENGAGED
    assert m.transition(SessionEvent.DOCK, docked=False) is SessionState.DOCKING
    assert m.transition(SessionEvent.DOCKED, docked=True) is SessionState.IDLE_DOCKED


def test_resume_on_dock_is_idle_docked_and_docked_flag_ignored_elsewhere() -> None:
    m = SessionMachine()
    assert m.transition(SessionEvent.RESUME, docked=True) is SessionState.IDLE_DOCKED
    assert m.transition(SessionEvent.ENGAGE, docked=True) is SessionState.ENGAGED


def test_resume_on_dock_then_stop_and_resume_on_dock_again() -> None:
    m = SessionMachine()
    assert m.transition(SessionEvent.RESUME, docked=True) is SessionState.IDLE_DOCKED
    assert m.transition(SessionEvent.STOP, docked=True) is SessionState.HALTED
    assert m.transition(SessionEvent.RESUME, docked=True) is SessionState.IDLE_DOCKED


def test_knocked_off_dock_low_battery_still_docks() -> None:
    """Scenario A: IDLE_DOCKED, knocked off (or stale docked=True on RESUME), then dock_pct."""
    m = SessionMachine()
    assert m.transition(SessionEvent.RESUME, docked=True) is SessionState.IDLE_DOCKED
    # robot is now off the dock; the battery reflex fires DOCK with charging lost
    assert m.transition(SessionEvent.DOCK, docked=False) is SessionState.DOCKING
    assert m.transition(SessionEvent.DOCKED, docked=True) is SessionState.IDLE_DOCKED


def test_dock_while_charging_stays_idle_docked() -> None:
    m = SessionMachine()
    m.transition(SessionEvent.RESUME, docked=True)
    assert m.transition(SessionEvent.DOCK, docked=True) is SessionState.IDLE_DOCKED  # no drive
    m.transition(SessionEvent.ENGAGE, docked=True)
    assert m.transition(SessionEvent.DOCK, docked=True) is SessionState.IDLE_DOCKED  # no drive


def test_dock_failed_then_carried_to_the_dock_goes_quiet() -> None:
    """Scenario B: DOCK_FAILED -> ENGAGED, owner carries it to the dock, charging detected."""
    m = SessionMachine()
    m.transition(SessionEvent.RESUME, docked=False)
    assert m.transition(SessionEvent.DOCK, docked=False) is SessionState.DOCKING
    assert m.transition(SessionEvent.DOCK_FAILED, docked=False) is SessionState.ENGAGED
    assert m.transition(SessionEvent.DOCKED, docked=True) is SessionState.IDLE_DOCKED


def test_full_session_walk() -> None:
    m = SessionMachine()
    m._state = SessionState.IDLE_DOCKED
    for ev, st, docked in [
        (SessionEvent.ENGAGE, SessionState.ENGAGED, True),
        (SessionEvent.DOCK, SessionState.DOCKING, False),
        (SessionEvent.DOCKED, SessionState.IDLE_DOCKED, True),
        (SessionEvent.STOP, SessionState.HALTED, True),
    ]:
        assert m.transition(ev, docked=docked) is st
