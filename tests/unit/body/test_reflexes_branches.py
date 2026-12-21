"""Branch coverage of body/reflexes.py: the paths the main reflexes tests did not reach.

WatchedPort without a watchdog (the runtime may build it before the watchdog exists) still counts
motion and passes look/express/state straight through; Reflexes without an EmergencyStop never
trips the latch from sync_emergency. Built over the real FakeBodyPort and the real Reflexes
constructor.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from aibrain.body.fake import FakeBodyPort
from aibrain.body.reflexes import Reflexes, WatchedPort
from aibrain.core.clock import ManualClock
from aibrain.core.config import BrainConfig
from aibrain.core.events import Origin
from aibrain.core.state import SessionState

pytestmark = pytest.mark.unit

OWNER = Origin.OWNER_VERIFIED


@pytest.mark.asyncio
async def test_watched_port_without_a_watchdog_counts_motion_and_passes_through() -> None:
    fake = FakeBodyPort(hold=True)
    fake.session = SessionState.ENGAGED
    wp = WatchedPort(fake, None)
    task = asyncio.get_running_loop().create_task(
        wp.drive(0.2, 0.0, 0.5, origin=OWNER, task_id="d")
    )
    for _ in range(5):
        await asyncio.sleep(0)
    assert wp.motion_active
    fake.release()
    assert (await task).ok is True
    assert not wp.motion_active
    assert (await wp.look(origin=OWNER, task_id="l")) is fake.snapshot
    assert (await wp.express("wave")).reason == "express_unavailable"
    assert wp.state() == fake.state()
    assert not wp.motion_active  # look/express/state are not motion


@pytest.mark.asyncio
async def test_sync_emergency_without_an_emergency_stop_never_stops() -> None:
    fake = FakeBodyPort()
    published: list[Any] = []
    rx = Reflexes(
        fake,
        BrainConfig(),
        clock=ManualClock(1_000_000_000_000),
        publish=lambda topic, ev: published.append((topic, ev)),
        motion_active=lambda: False,
    )
    halted_before = fake.state().halted
    assert await rx.sync_emergency() is False
    assert fake.state().halted == halted_before
    assert not any(c.name == "stop" for c in fake.calls)
