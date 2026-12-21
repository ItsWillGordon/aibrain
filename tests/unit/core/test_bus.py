import asyncio
import logging
import threading

import pytest

from aibrain.core import bus as busmod
from aibrain.core.bus import (
    DROP_OLDEST,
    LATEST_WINS,
    RING,
    Bus,
    SubscriptionClosed,
    spawn,
)
from aibrain.core.clock import ManualClock
from aibrain.core.events import BatteryUpdated, Origin, ResumeRequested, StopRequested

pytestmark = pytest.mark.unit


def hb(i: int) -> BatteryUpdated:
    return BatteryUpdated(ts_ns=i, trace_id="t", battery_pct=float(i), charging=False)


def stop(i: int = 0) -> StopRequested:
    return StopRequested(ts_ns=i, trace_id="t", origin=Origin.HEARD_AMBIENT, channel="voice")


def drain(sub: busmod.Subscription) -> list[int]:
    out: list[int] = []
    while sub.pending():
        out.append(sub.get_nowait().ts_ns)
    return out


@pytest.mark.asyncio
async def test_latest_wins() -> None:
    bus = Bus(ManualClock())
    bus.set_policy("frames", LATEST_WINS)
    sub = await bus.subscribe("frames")
    for i in range(5):
        bus.publish("frames", hb(i))
    assert drain(sub) == [4]
    assert bus.drops() == {"frames": 4}


@pytest.mark.asyncio
async def test_ring_and_drop_oldest() -> None:
    bus = Bus(ManualClock())
    bus.set_policy("audio", RING(3))
    bus.set_policy("misc", DROP_OLDEST(2))
    a = await bus.subscribe("audio")
    m = await bus.subscribe("misc")
    for i in range(5):
        bus.publish("audio", hb(i))
        bus.publish("misc", hb(i))
    assert drain(a) == [2, 3, 4]
    assert drain(m) == [3, 4]
    assert bus.drops() == {"audio": 2, "misc": 3}
    assert bus.policy("audio").capacity == 3 and bus.policy("nope") is busmod.DEFAULT_POLICY


def test_policy_capacity_validated() -> None:
    with pytest.raises(ValueError):
        RING(0)
    with pytest.raises(ValueError):
        DROP_OLDEST(0)


@pytest.mark.asyncio
async def test_no_drop_under_capacity_and_per_subscriber_queues() -> None:
    clock = ManualClock(start_ns=7)
    bus = Bus(clock)
    s1 = await bus.subscribe("t")
    s2 = await bus.subscribe("t")
    assert bus.last_publish_ns("t") is None
    bus.publish("t", hb(1))
    bus.publish("other", hb(9))  # nobody listens: fine
    assert drain(s1) == [1] and drain(s2) == [1]
    assert bus.drops() == {} and bus.last_publish_ns("t") == 7


@pytest.mark.asyncio
async def test_safety_lane_first_and_never_dropped_under_full_queue() -> None:
    bus = Bus(ManualClock())
    bus.set_policy("t", DROP_OLDEST(2))
    sub = await bus.subscribe("t")
    for i in range(10):
        bus.publish("t", hb(i))
    resume = ResumeRequested(
        ts_ns=100, trace_id="t", origin=Origin.OWNER_VERIFIED, channel="console"
    )
    bus.publish("t", stop(50))
    bus.publish("t", resume)
    for i in range(10, 20):
        bus.publish("t", hb(i))
    first = sub.get_nowait()
    second = sub.get_nowait()
    assert isinstance(first, StopRequested) and isinstance(second, ResumeRequested)
    assert drain(sub) == [18, 19]
    assert bus.drops() == {"t": 18}  # only heartbeats counted, the safety lane lost nothing


@pytest.mark.asyncio
async def test_safety_lane_unbounded() -> None:
    bus = Bus(ManualClock())
    bus.set_policy("t", LATEST_WINS)
    sub = await bus.subscribe("t")
    for i in range(1000):
        bus.publish("t", stop(i))
    assert sub.pending() == 1000
    assert bus.drops() == {}


@pytest.mark.asyncio
async def test_flood_10k_with_interleaved_stops_none_dropped_first_and_in_order() -> None:
    bus = Bus(ManualClock())
    bus.set_policy("t", DROP_OLDEST(2))
    sub = await bus.subscribe("t")  # slow subscriber: never drains during the flood
    stops = 0
    for i in range(10_000):
        bus.publish("t", hb(i))
        if i % 3 == 0:
            bus.publish("t", stop(i))
            stops += 1
    assert stops > 2048  # a bounded safety deque (maxlen=2048) would lose stops here
    got = [sub.get_nowait() for _ in range(stops)]
    assert all(isinstance(e, StopRequested) for e in got)
    assert [e.ts_ns for e in got] == list(range(0, 10_000, 3))
    assert drain(sub) == [9998, 9999]  # the normal lane kept only its newest two
    assert bus.drops() == {"t": 9_998}


@pytest.mark.asyncio
async def test_publish_threadsafe_from_real_thread_wakes_waiter() -> None:
    bus = Bus(ManualClock())
    sub = await bus.subscribe("t")
    waiter = asyncio.ensure_future(sub.get())
    await asyncio.sleep(0)
    t = threading.Thread(target=bus.publish_threadsafe, args=("t", stop(5)))
    t.start()
    got = await asyncio.wait_for(waiter, timeout=2)
    t.join()
    assert isinstance(got, StopRequested) and got.ts_ns == 5


def test_publish_threadsafe_without_loop_raises() -> None:
    with pytest.raises(RuntimeError):
        Bus(ManualClock()).publish_threadsafe("t", stop())


def test_loop_bound_once_by_first_subscriber() -> None:
    bus = Bus(ManualClock())
    first = asyncio.new_event_loop()
    second = asyncio.new_event_loop()
    try:
        first.run_until_complete(bus.subscribe("a"))
        with pytest.raises(RuntimeError, match="another event loop"):
            second.run_until_complete(bus.subscribe("b"))
        first.run_until_complete(bus.subscribe("c"))  # the bound loop may subscribe again
        assert bus._loop is first
    finally:
        second.close()
        first.close()


def test_publish_threadsafe_raises_when_loop_stopped_or_closed() -> None:
    bus = Bus(ManualClock())
    loop = asyncio.new_event_loop()
    try:
        sub = loop.run_until_complete(bus.subscribe("t"))
        # the loop is stopped but not closed (shutdown): raise, never queue silently
        with pytest.raises(RuntimeError, match="not running"):
            bus.publish_threadsafe("t", stop(1))
        loop.run_until_complete(asyncio.sleep(0))
        assert sub.pending() == 0  # nothing was queued for later delivery
    finally:
        loop.close()
    with pytest.raises(RuntimeError, match="not running"):
        bus.publish_threadsafe("t", stop(2))  # closed


@pytest.mark.asyncio
async def test_get_blocks_then_wakes_and_close_ends() -> None:
    bus = Bus(ManualClock())
    sub = await bus.subscribe("t")
    waiter = asyncio.ensure_future(sub.get())
    await asyncio.sleep(0)
    assert not waiter.done()
    bus.publish("t", hb(1))
    assert (await waiter).ts_ns == 1
    waiter2 = asyncio.ensure_future(sub.get())
    await asyncio.sleep(0)
    sub.close()
    with pytest.raises(SubscriptionClosed):
        await waiter2
    sub.close()  # idempotent
    bus.publish("t", hb(2))
    assert sub.pending() == 0


@pytest.mark.asyncio
async def test_closed_subscription_still_drains_pending() -> None:
    bus = Bus(ManualClock())
    sub = await bus.subscribe("t")
    bus.publish("t", hb(1))
    sub.close()
    assert (await sub.get()).ts_ns == 1
    with pytest.raises(SubscriptionClosed):
        await sub.get()


@pytest.mark.asyncio
async def test_spawn_returns_result_and_logs_and_reraises(caplog: pytest.LogCaptureFixture) -> None:
    async def ok() -> int:
        return 3

    async def boom() -> None:
        raise RuntimeError("bad")

    assert await spawn("ok", ok()) == 3
    with caplog.at_level(logging.ERROR, logger="aibrain.core.bus"):
        task = spawn("boomer", boom())
        with pytest.raises(RuntimeError):
            await task
    assert any("boomer" in r.getMessage() for r in caplog.records)
    await asyncio.sleep(0)
    assert task not in busmod._TASKS


@pytest.mark.asyncio
async def test_spawn_cancellation_is_not_logged_as_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def forever() -> None:
        await asyncio.sleep(3600)

    with caplog.at_level(logging.ERROR, logger="aibrain.core.bus"):
        task = spawn("forever", forever())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not caplog.records
