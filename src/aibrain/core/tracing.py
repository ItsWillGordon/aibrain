"""Trace ids: one short id ties an event to the log lines and commands it caused."""

from __future__ import annotations

import uuid


def new_trace_id() -> str:
    """A fresh 16-hex-char trace id."""
    return uuid.uuid4().hex[:16]
