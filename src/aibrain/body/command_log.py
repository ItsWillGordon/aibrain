"""Append-only record of every body command and decision. Critical path.

The unexpected-motion monitor reads this log to tell a commanded movement from an uncommanded
one. Each line is one JSON object: kind, origin, session id, start, expected duration, the
governor's verdict and reasons. No message text, handles, scenes or secrets are ever recorded.
The file is opened for append only (mode 0600); nothing here rewrites or deletes a line.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from aibrain.core.clock import Clock

PHASE_DECISION = "decision"  # the governor verdict for a request (allowed or refused)
PHASE_START = "start"  # an allowed command began
PHASE_END = "end"  # it finished (ok or not)
PHASE_STOP = "stop"  # a STOP was issued
PHASES = (PHASE_DECISION, PHASE_START, PHASE_END, PHASE_STOP)

DEFAULT_MEMORY = 4096
_ID_MAX = 64
_BAD_ID = re.compile(r"[^A-Za-z0-9_.:\-]")


def clean_id(value: str) -> str:
    """A task or session id made safe for the log: at most 64 chars of [A-Za-z0-9_.:-]."""
    return _BAD_ID.sub("_", value)[:_ID_MAX]


@dataclass(frozen=True)
class CommandRecord:
    seq: int
    ts_ns: int  # wall clock
    mono_ns: int
    phase: str
    kind: str
    origin: str
    session_id: str
    task_id: str
    expected_duration_s: float
    allowed: bool
    reason: str
    reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    ly: float = 0.0
    rx: float = 0.0
    degrees: float = 0.0
    ok: bool | None = None  # PHASE_END: did the command succeed
    detail: str = ""  # short reason code only, never free text from outside


class CommandLog:
    """Append-only: `append` adds one line to the file (when a path is given) and to a bounded
    in-memory window the monitor reads. There is no update or delete."""

    def __init__(self, path: Path | None, clock: Clock, *, memory: int = DEFAULT_MEMORY) -> None:
        if memory < 1:
            raise ValueError("memory must be at least 1")
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        self._recent: deque[CommandRecord] = deque(maxlen=memory)
        self._fd: int | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(
                path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600
            )
            os.fchmod(self._fd, 0o600)

    @property
    def path(self) -> Path | None:
        return self._path

    def append(
        self,
        *,
        phase: str,
        kind: str,
        origin: str,
        session_id: str = "",
        task_id: str = "",
        expected_duration_s: float = 0.0,
        allowed: bool,
        reason: str,
        reasons: Iterable[str] = (),
        notes: Iterable[str] = (),
        ly: float = 0.0,
        rx: float = 0.0,
        degrees: float = 0.0,
        ok: bool | None = None,
        detail: str = "",
    ) -> CommandRecord:
        """Record one line. OSError propagates: the caller refuses motion it cannot log."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        with self._lock:
            if self._path is not None and self._fd is None:
                raise OSError("command log is closed")
            rec = CommandRecord(
                seq=self._seq + 1,
                ts_ns=self._clock.time_ns(),
                mono_ns=self._clock.monotonic_ns(),
                phase=phase,
                kind=kind,
                origin=origin,
                session_id=clean_id(session_id),
                task_id=clean_id(task_id),
                expected_duration_s=float(expected_duration_s),
                allowed=allowed,
                reason=reason,
                reasons=tuple(reasons),
                notes=tuple(notes),
                ly=float(ly),
                rx=float(rx),
                degrees=float(degrees),
                ok=ok,
                detail=clean_id(detail),
            )
            if self._fd is not None:
                line = json.dumps(asdict(rec), separators=(",", ":"), allow_nan=False) + "\n"
                data = line.encode("utf-8")
                written = os.write(self._fd, data)
                if written != len(data):
                    raise OSError("short write to the command log")
            self._seq = rec.seq  # counted only once the line is down
            self._recent.append(rec)
            return rec

    def recent(self) -> tuple[CommandRecord, ...]:
        """The in-memory window, oldest first."""
        with self._lock:
            return tuple(self._recent)

    def since(self, seq: int) -> tuple[CommandRecord, ...]:
        """Records with a sequence number above `seq` (still in the window)."""
        with self._lock:
            return tuple(r for r in self._recent if r.seq > seq)

    def commanded_at(
        self, mono_ns: int, *, lead_s: float = 1.0, grace_s: float = 1.0, settle_s: float = 5.0
    ) -> bool:
        """True when an allowed command covers `mono_ns` from `lead_s` before its
        START to the later of `grace_s` after its END and start + expected duration + `settle_s`
        (a dock's END is written at the ACK while the robot still drives to the dock; a drive
        above 0.5 coasts). With no END (a lost write) the second alone. Every START counts, so a
        second command that reuses a task id never hides the first; an END closes the latest
        earlier START of its (kind, task, session) key."""
        starts: list[CommandRecord] = []
        open_by_key: dict[tuple[str, str, str], CommandRecord] = {}
        end_of: dict[int, CommandRecord] = {}
        for r in self.recent():
            key = (r.kind, r.task_id, r.session_id)
            if r.phase == PHASE_START and r.allowed:
                starts.append(r)
                open_by_key[key] = r
            elif r.phase == PHASE_END:
                st = open_by_key.pop(key, None)
                if st is not None:
                    end_of[st.seq] = r
        for s in starts:
            e = end_of.get(s.seq)
            stop_ns = s.mono_ns + int((s.expected_duration_s + settle_s) * 1e9)
            if e is not None:
                stop_ns = max(stop_ns, e.mono_ns + int(grace_s * 1e9))
            if s.mono_ns - int(lead_s * 1e9) <= mono_ns <= stop_ns:
                return True
        return False

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
