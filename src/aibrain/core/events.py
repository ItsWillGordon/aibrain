"""Typed bus events and the Origin taint enum."""

from __future__ import annotations

import enum
from typing import Any, Generic, TypeVar, cast, get_origin

import msgspec

T = TypeVar("T")


class Origin(enum.Enum):
    """Where an instruction came from. Taint, never upgraded by content."""

    OWNER_VERIFIED = "owner_verified"
    HEARD_ADDRESSED = "heard_addressed"
    HEARD_AMBIENT = "heard_ambient"
    SEEN_TEXT = "seen_text"
    MESSAGE_ALLOWLISTED = "message_allowlisted"
    MESSAGE_OTHER = "message_other"
    SYSTEM = "system"


_COMMAND = frozenset({Origin.OWNER_VERIFIED, Origin.MESSAGE_ALLOWLISTED})
_ACT = _COMMAND | {Origin.HEARD_ADDRESSED, Origin.SYSTEM}


def may_command(origin: Origin) -> bool:
    """Owner-tier commands: only the verified owner or an allow-listed message sender."""
    return origin in _COMMAND


def may_act(origin: Origin) -> bool:
    """May trigger any action. Ambient speech, seen text and unknown senders never can."""
    return origin in _ACT


def may_stop(origin: Origin) -> bool:
    """STOP can only halt, so every origin may request it."""
    del origin  # deliberately unconditional: no origin is ever refused a halt
    return True


class Untrusted(Generic[T]):  # noqa: UP046 - msgspec generic alias handling is simplest with Generic
    """Text from an outside party. It cannot be formatted or concatenated by accident."""

    __slots__ = ("_value",)

    def __init__(self, value: T) -> None:
        self._value = value

    @property
    def unsafe_value(self) -> T:
        return self._value

    def __str__(self) -> str:
        raise TypeError("Untrusted text must be read through .unsafe_value")

    def __format__(self, format_spec: str) -> str:
        raise TypeError("Untrusted text must be read through .unsafe_value")

    def __add__(self, other: object) -> Any:
        raise TypeError("Untrusted text cannot be concatenated")

    def __radd__(self, other: object) -> Any:
        raise TypeError("Untrusted text cannot be concatenated")

    def __repr__(self) -> str:
        return "Untrusted(<redacted>)"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Untrusted):
            return False
        return bool(self._value == cast("Untrusted[Any]", other)._value)

    def __hash__(self) -> int:
        return hash(self._value)


class _Event(msgspec.Struct, frozen=True, tag=True, kw_only=True):
    ts_ns: int
    trace_id: str


class StopRequested(_Event, frozen=True, tag=True, kw_only=True):
    origin: Origin
    channel: str
    sender_id: str = ""


class ResumeRequested(_Event, frozen=True, tag=True, kw_only=True):
    origin: Origin
    channel: str
    sender_id: str = ""


class ChannelMessage(_Event, frozen=True, tag=True, kw_only=True):
    channel: str
    person_id: str
    text: Untrusted[str]
    age_s: float


class BodyStateChanged(_Event, frozen=True, tag=True, kw_only=True):
    halted: bool
    link_up: bool


class BatteryUpdated(_Event, frozen=True, tag=True, kw_only=True):
    battery_pct: float
    charging: bool


class Announce(_Event, frozen=True, tag=True, kw_only=True):
    kind: str
    text_key: str
    args: dict[str, str] = {}


class GovernorLevelChanged(_Event, frozen=True, tag=True, kw_only=True):
    level: str


class ThermalChanged(_Event, frozen=True, tag=True, kw_only=True):
    level: str


class SessionStateChanged(_Event, frozen=True, tag=True, kw_only=True):
    state: str


Event = (
    StopRequested
    | ResumeRequested
    | ChannelMessage
    | BodyStateChanged
    | BatteryUpdated
    | Announce
    | GovernorLevelChanged
    | ThermalChanged
    | SessionStateChanged
)

SAFETY_EVENTS: tuple[type[Any], ...] = (StopRequested, ResumeRequested)


def _enc_hook(obj: Any) -> Any:
    if isinstance(obj, Untrusted):
        return cast("Untrusted[Any]", obj).unsafe_value
    raise NotImplementedError(f"cannot encode {type(obj).__name__}")


def _dec_hook(typ: Any, obj: Any) -> Any:
    if typ is Untrusted or get_origin(typ) is Untrusted:
        return Untrusted(obj)
    raise NotImplementedError(f"cannot decode {typ}")


_ENCODER = msgspec.msgpack.Encoder(enc_hook=_enc_hook)
_DECODER = msgspec.msgpack.Decoder(Event, dec_hook=_dec_hook)


def encode(event: Event) -> bytes:
    return _ENCODER.encode(event)


def decode(data: bytes) -> Event:
    return _DECODER.decode(data)
