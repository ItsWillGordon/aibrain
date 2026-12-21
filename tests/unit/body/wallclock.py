"""Margins for the few tests that measure real time (threads, sockets, a blocked event loop).

Those tests carry `@pytest.mark.wallclock`. Their upper bounds are multiplied by
AIBRAIN_WALLCLOCK_SLACK (default 1), so a slow shared runner can widen them without the bounds
being loosened for everyone: `AIBRAIN_WALLCLOCK_SLACK=5 pytest`. Lower bounds are never scaled.
Written for the public copy of this repo.
"""

from __future__ import annotations

import os


def _slack() -> float:
    try:
        value = float(os.environ.get("AIBRAIN_WALLCLOCK_SLACK", "1"))
    except ValueError:
        return 1.0
    return value if 1.0 <= value <= 100.0 else 1.0


SLACK = _slack()


def within(seconds: float) -> float:
    """An upper bound in real seconds, widened by the slack factor."""
    return seconds * SLACK
