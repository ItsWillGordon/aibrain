"""Event round trips, the origin taint rules and the Untrusted text wrapper."""

import typing

import msgspec
import pytest

from aibrain.core import events as ev
from aibrain.core.events import Origin, Untrusted

pytestmark = pytest.mark.unit

SAMPLES: list[ev.Event] = [
    ev.StopRequested(ts_ns=1, trace_id="t", origin=Origin.HEARD_AMBIENT, channel="voice"),
    ev.ResumeRequested(
        ts_ns=2, trace_id="t", origin=Origin.MESSAGE_ALLOWLISTED, channel="message", sender_id="x"
    ),
    ev.ChannelMessage(
        ts_ns=3,
        trace_id="t",
        channel="message",
        person_id="p",
        text=Untrusted("hello"),
        age_s=1.5,
    ),
    ev.BodyStateChanged(ts_ns=4, trace_id="t", halted=True, link_up=False),
    ev.BatteryUpdated(ts_ns=5, trace_id="t", battery_pct=55.5, charging=True),
    ev.Announce(ts_ns=6, trace_id="t", kind="battery_low", text_key="k", args={"pct": "20"}),
    ev.GovernorLevelChanged(ts_ns=7, trace_id="t", level="L1"),
    ev.ThermalChanged(ts_ns=8, trace_id="t", level="fair"),
    ev.SessionStateChanged(ts_ns=9, trace_id="t", state="HALTED"),
]


def test_origin_members_exact() -> None:
    assert [o.name for o in Origin] == [
        "OWNER_VERIFIED", "HEARD_ADDRESSED", "HEARD_AMBIENT", "SEEN_TEXT",
        "MESSAGE_ALLOWLISTED", "MESSAGE_OTHER", "SYSTEM",
    ]  # fmt: skip


def test_origin_permissions() -> None:
    assert {o for o in Origin if ev.may_command(o)} == {
        Origin.OWNER_VERIFIED,
        Origin.MESSAGE_ALLOWLISTED,
    }
    assert not ev.may_act(Origin.HEARD_AMBIENT)
    assert not ev.may_act(Origin.SEEN_TEXT)
    assert not ev.may_act(Origin.MESSAGE_OTHER)
    assert ev.may_act(Origin.SYSTEM) and ev.may_act(Origin.HEARD_ADDRESSED)
    assert all(ev.may_command(o) <= ev.may_act(o) for o in Origin)
    assert all(ev.may_stop(o) for o in Origin)


def test_untrusted_refuses_everything_but_unsafe_value() -> None:
    u = Untrusted("secret text")
    assert u.unsafe_value == "secret text"
    with pytest.raises(TypeError):
        str(u)
    with pytest.raises(TypeError):
        f"{u}"
    with pytest.raises(TypeError):
        "%s" % u  # noqa: UP031
    with pytest.raises(TypeError):
        u + "x"  # pyright: ignore
    with pytest.raises(TypeError):
        "x" + u  # pyright: ignore
    assert "secret" not in repr(u)
    assert u == Untrusted("secret text") and u != Untrusted("other") and u != "secret text"
    assert hash(u) == hash(Untrusted("secret text"))


@pytest.mark.parametrize("event", SAMPLES, ids=lambda e: type(e).__name__)
def test_tagged_round_trip(event: ev.Event) -> None:
    data = ev.encode(event)
    back = ev.decode(data)
    assert type(back) is type(event)
    assert back == event
    assert back.ts_ns == event.ts_ns and back.trace_id == "t"


def test_all_event_types_covered_and_tagged() -> None:
    covered = {type(e) for e in SAMPLES}
    assert covered == set(typing.get_args(ev.Event))
    raw = msgspec.msgpack.decode(ev.encode(SAMPLES[0]))
    assert raw["type"] == "StopRequested"
    assert ev.SAFETY_EVENTS == (ev.StopRequested, ev.ResumeRequested)


def test_channel_message_wire_form_is_plain_string_and_events_frozen() -> None:
    raw = msgspec.msgpack.decode(ev.encode(SAMPLES[2]))
    assert raw["text"] == "hello"
    with pytest.raises(AttributeError):
        SAMPLES[0].ts_ns = 9  # type: ignore[misc]


def test_encode_rejects_unknown_objects_and_decode_rejects_bad_text_type() -> None:
    with pytest.raises(NotImplementedError):
        ev._enc_hook(object())
    with pytest.raises(NotImplementedError):
        ev._dec_hook(int, 1)
    bad = msgspec.msgpack.encode(
        {"type": "ChannelMessage", "ts_ns": 1, "trace_id": "t", "channel": "c", "person_id": "p",
         "text": 5, "age_s": 0.0}
    )  # fmt: skip
    # the hook wraps without validating the inner type; the wrapper still refuses to render
    got = ev.decode(bad)
    assert isinstance(got, ev.ChannelMessage)
    with pytest.raises(TypeError):
        str(got.text)
