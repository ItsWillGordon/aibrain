"""Session state machine. Explicit transitions only: no timer edges exist."""

from __future__ import annotations

import enum


class SessionState(enum.Enum):
    IDLE_DOCKED = "idle_docked"
    ENGAGED = "engaged"
    DOCKING = "docking"
    HALTED = "halted"


class SessionEvent(enum.Enum):
    STOP = "stop"  # any STOP, from any state
    RESUME = "resume"  # allow-listed resume or console resume
    ENGAGE = "engage"  # a session starts: the wake word or an owner command
    DOCK = "dock"  # session end, owner dock command or low battery
    DOCKED = "docked"  # charging confirmed (an event, never inactivity)
    DOCK_FAILED = "dock_failed"  # dock skill gave up: back to ENGAGED (needs_human handled above)


class IllegalTransition(Exception):
    def __init__(self, state: SessionState, event: SessionEvent) -> None:
        super().__init__(f"illegal session transition {state.name} --{event.name}--> ?")
        self.state = state
        self.event = event


S = SessionState
E = SessionEvent

# Targets when NOT charging (docked=False). With docked=True, RESUME and DOCK land in
# IDLE_DOCKED instead (see ON_DOCK_EVENTS); every other edge ignores the flag.
EDGES: dict[tuple[SessionState, SessionEvent], SessionState] = {
    (S.IDLE_DOCKED, E.STOP): S.HALTED,
    (S.ENGAGED, E.STOP): S.HALTED,
    (S.DOCKING, E.STOP): S.HALTED,
    (S.HALTED, E.STOP): S.HALTED,
    (S.HALTED, E.RESUME): S.ENGAGED,  # off the dock; with docked=True it is IDLE_DOCKED instead
    (S.IDLE_DOCKED, E.ENGAGE): S.ENGAGED,
    (S.IDLE_DOCKED, E.DOCK): S.DOCKING,  # knocked/carried off the dock: low battery always docks
    (S.ENGAGED, E.DOCK): S.DOCKING,  # low battery always docks; there is no inactivity edge
    (S.ENGAGED, E.DOCKED): S.IDLE_DOCKED,  # carried to the dock: charging detected, go quiet
    (S.DOCKING, E.DOCKED): S.IDLE_DOCKED,
    (S.DOCKING, E.DOCK_FAILED): S.ENGAGED,
}

# Events whose target becomes IDLE_DOCKED when charging is confirmed (already on the dock:
# nothing to drive, and docked/idle never moves or speaks).
ON_DOCK_EVENTS: frozenset[SessionEvent] = frozenset({E.RESUME, E.DOCK})


class SessionMachine:
    """Starts HALTED (fail-safe); only an explicit RESUME leaves it."""

    def __init__(self) -> None:
        self._state = SessionState.HALTED

    @property
    def state(self) -> SessionState:
        return self._state

    def transition(self, event: SessionEvent, *, docked: bool) -> SessionState:
        """`docked` (charging confirmed now) is required on every call so no caller can omit it.

        It changes only RESUME and DOCK: on the dock both land in IDLE_DOCKED. Off the dock,
        RESUME is ENGAGED and DOCK is DOCKING. HALTED still blocks DOCK (KeyError first).
        """
        try:
            new = EDGES[(self._state, event)]
        except KeyError:
            raise IllegalTransition(self._state, event) from None
        if docked and event in ON_DOCK_EVENTS:
            new = SessionState.IDLE_DOCKED
        self._state = new
        return new
