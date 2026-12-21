import asyncio

import pytest

from aibrain.core.clock import ManualClock, SystemClock

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_manual_clock_wakes_in_due_order() -> None:
    clock = ManualClock(start_ns=100)
    order: list[str] = []

    async def sleeper(name: str, s: float) -> None:
        await clock.sleep(s)
        order.append(name)

    tasks = [
        asyncio.ensure_future(sleeper("c", 3)),
        asyncio.ensure_future(sleeper("a", 1)),
        asyncio.ensure_future(sleeper("b", 2)),
    ]
    await asyncio.sleep(0)
    assert clock.pending() == 3
    clock.advance(0.5)
    await asyncio.sleep(0)
    assert order == []
    clock.advance(1.6)  # a and b due, c not
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert order == ["a", "b"]
    assert clock.monotonic_ns() == 100 + 2_100_000_000
    clock.advance(10)
    await asyncio.gather(*tasks)
    assert order == ["a", "b", "c"]
    assert clock.pending() == 0
    assert clock.time_ns() == clock.monotonic_ns()


@pytest.mark.asyncio
async def test_manual_clock_cancelled_sleeper_is_skipped() -> None:
    clock = ManualClock()
    task = asyncio.ensure_future(clock.sleep(1))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    clock.advance(2)  # the cancelled future is done: no InvalidStateError
    assert clock.monotonic_ns() == 2_000_000_000


@pytest.mark.asyncio
async def test_system_clock() -> None:
    c = SystemClock()
    a = c.monotonic_ns()
    await c.sleep(0)
    assert c.monotonic_ns() >= a
    assert c.time_ns() > 0
