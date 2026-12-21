"""The two types the body port shares with the robot-link client.

The robot link and the client that speaks to it are private and not part of this repo. The port
only needs to know whether the link is up and how a refusal from it looks, so those two types
live here (this file was written for the public copy to hold them). Anything that fits
`port.BridgeLike` can stand in for the client; `aibrain.sim.link.SimLink` does in the tests.
"""

from __future__ import annotations

from enum import Enum


class BridgeError(Exception):
    """The bridge refused a request, closed the connection, or could not be reached.

    ``str(e)`` is the bridge's own refusal reason, unchanged (``no_lease``, ``stop_latched``, ...)
    for a refusal; ``reason`` repeats it (None when the error is not a refusal) and ``hint`` may
    say, in words, what that answer means for the call that got it.
    """

    def __init__(self, msg: str = "", *, reason: str | None = None, hint: str = "") -> None:
        super().__init__(msg)
        self.reason = reason
        self.hint = hint


class ClientState(Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    LOST = "lost"
