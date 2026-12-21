"""Governor L3 shedder for llama-server.

There is no shedder at L1/L2 for llama-server (a restart with a smaller context frees about
32 MB of KV cache but costs a cold weight page-in and loses the checkpoints); L3 unloads it and
chat degrades to the reflex tier, the intent tier and escalation.

shed()     writes $AIBRAIN_STATE/llm-shed, then `launchctl kill SIGTERM gui/<uid>/<label>`. The
           model server's launcher script (not in this repo) exits 0 without starting while
           the flag exists, so a launchd respawn (KeepAlive SuccessfulExit false) or a
           supervisor kickstart leaves the server down.
restore()  removes the flag, then `launchctl kickstart gui/<uid>/<label>` (no -k: a running job
           is left alone).

Neither counts on the launcher's crash ladder: the ladder counts only exits of
llama-server that the launcher did not ask for. The shed's SIGTERM reaches the launcher, which
forwards it and records a clean exit; a restore's kickstart is a start, and starts are not counted.
A launchctl that fails is logged, never raised: the flag stays (the server cannot come back
behind the governor's back) and the governor's tick goes on.

The governor restores a shedder when the level falls below its `min_level` (here: on the way
down to L2), after its restore hold: the level must stay below L3 for
MIN_SHED_S, doubled per re-shed within MAX_SHED_S of the last restore, up to MAX_SHED_S. The shed
freed about 3.3 GB and dropped swap from 1.25 to 0.67 GB when measured, which clears the
swap-growth signal that caused it; the reload brings it back, so without a hold
L3 -> shed -> L2 -> restore -> L3 loops. `is_shed(state_dir)` lets the supervisor skip the llm
health restart while the flag exists.

register_llm_shedder() is called by the supervisor wiring (build_supervisor). A flag already there
at start-up (a supervisor restart during a shed, or the owner's own shed) is adopted: the governor
lists it as shed and restores it the normal way, so nobody has to remove it by hand.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

__all__ = [
    "LAUNCHCTL",
    "MAX_SHED_S",
    "MIN_SHED_S",
    "SHED_FLAG",
    "LlamaShedder",
    "flag_age_s",
    "is_shed",
    "register_llm_shedder",
]

_log = logging.getLogger("aibrain.core.llm_shed")

SHED_FLAG = "llm-shed"  # the launcher script checks for the same name
LAUNCHCTL = "/bin/launchctl"
DEFAULT_LABEL = "dev.aibrain.localmodel"
TIMEOUT_S = 10.0
# Restore hold: 5 min below L3 first; the governor's swap_window_s (1 h) at most, the span
# over which a reload's swap rise is still measured against the samples from before the shed.
MIN_SHED_S = 300.0
MAX_SHED_S = 3600.0

Runner = Callable[[Sequence[str], float], "tuple[int, str]"]


class _Registry(Protocol):
    def register(self, shedder: LlamaShedder) -> None: ...

    def adopt_shed(self, name: str, *, age_s: float = 0.0) -> bool: ...


def _run(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(  # noqa: S603 (fixed argv built here, no shell)
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return proc.returncode, proc.stdout


def is_shed(state_dir: Path) -> bool:
    return (state_dir / SHED_FLAG).exists()


def flag_age_s(state_dir: Path, wall: Callable[[], float] = time.time) -> float | None:
    """Seconds since the flag was written (its mtime); None without a flag; 0.0 if unreadable."""
    flag = state_dir / SHED_FLAG
    if not flag.exists():
        return None
    try:
        return max(0.0, wall() - flag.stat().st_mtime)
    except OSError:
        return 0.0


class LlamaShedder:
    """Unloads llama-server at L3; restores it when the governor comes back down."""

    name = "llm"
    min_level = 3
    min_shed_s = MIN_SHED_S
    max_shed_s = MAX_SHED_S

    def __init__(
        self,
        state_dir: Path,
        *,
        uid: int | None = None,
        label: str = DEFAULT_LABEL,
        runner: Runner | None = None,
        est_mb: float = 0.0,
    ) -> None:
        self._flag = state_dir / SHED_FLAG
        self._target = f"gui/{os.getuid() if uid is None else uid}/{label}"
        self._run: Runner = runner or _run
        # 0 = unmeasured; the governor's ShedBook keeps the measured value
        self._est_mb = est_mb
        self.last_exit: int | None = None

    @property
    def est_mb(self) -> float:
        return self._est_mb

    def shed(self) -> None:
        self._flag.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._flag.with_name(f".{SHED_FLAG}.{os.getpid()}.tmp")
        tmp.write_text("governor L3\n", encoding="utf-8")
        os.replace(tmp, self._flag)
        self.last_exit, out = self._run((LAUNCHCTL, "kill", "SIGTERM", self._target), TIMEOUT_S)
        if self.last_exit != 0:
            _log.warning(
                "llm shed: launchctl kill %s exited %s (%s); flag kept",
                self._target,
                self.last_exit,
                out.strip()[:200],
            )
        else:
            _log.info("llm shed: flag written, SIGTERM sent to %s", self._target)

    def restore(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._flag.unlink()
        self.last_exit, out = self._run((LAUNCHCTL, "kickstart", self._target), TIMEOUT_S)
        if self.last_exit != 0:
            _log.warning(
                "llm restore: launchctl kickstart %s exited %s (%s); flag removed, the "
                "supervisor's health check takes over",
                self._target,
                self.last_exit,
                out.strip()[:200],
            )
        else:
            _log.info("llm restore: flag removed, %s kickstarted", self._target)


def register_llm_shedder(
    governor: _Registry,
    state_dir: Path,
    *,
    uid: int | None = None,
    label: str = DEFAULT_LABEL,
    runner: Runner | None = None,
    wall: Callable[[], float] = time.time,
) -> LlamaShedder:
    """One call from the supervisor wiring (build_supervisor) once the model service is installed.
    A flag already present is adopted (the governor restores it after its hold)."""
    shedder = LlamaShedder(state_dir, uid=uid, label=label, runner=runner)
    governor.register(shedder)
    age = flag_age_s(state_dir, wall)
    if age is not None:
        governor.adopt_shed(shedder.name, age_s=age)
    return shedder
