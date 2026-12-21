"""The stop path never depends on the machine-load governor.

STOP reaches the robot at every governor level, including on the tick the governor rises to L3
and sheds; `stop_path_degraded` is False at every level; and the governor shares no import with
the body, so a slow or failing shed cannot sit in front of a stop.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import pytest

from aibrain.body.emergency import EmergencyStop
from aibrain.core.governor import Level, capabilities
from aibrain.core.pressure import Thermal
from aibrain.mind.router import ReflexKind, match
from tests.unit.core.test_governor_acceptance import TICK, UP_S, Rig

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]


class FakeStopClient:
    """Stands in for the pre-opened, stop-only bridge connection (SyncStopClient surface)."""

    def __init__(self) -> None:
        self.stops: list[float] = []
        self._lock = threading.Lock()

    def stop(self, timeout: float = 0.02) -> bool:
        with self._lock:
            self.stops.append(timeout)
        return True

    def count(self) -> int:
        with self._lock:
            return len(self.stops)


def test_stop_path_degraded_is_false_at_every_level() -> None:
    for level in Level:
        assert capabilities(level).stop_path_degraded is False


@pytest.mark.wallclock
def test_stop_works_at_l3_and_at_every_level() -> None:
    rig = Rig()
    client = FakeStopClient()
    es = EmergencyStop(client, count=3, gap_s=0.0)
    try:
        fired = 0
        from aibrain.core.pressure import UsageState

        steps = [
            ({}, Level.L0),
            ({"usage": UsageState.AMBER}, Level.L1),
            ({"thermal": Thermal.SERIOUS}, Level.L2),
            ({"pressure_level": 4}, Level.L3),
        ]
        for fields, level in steps:
            if fields:
                rig.run(UP_S + 3 * TICK, **fields)
            assert rig.gov.level is level
            # the text STOP reflex still matches, and STOP reaches the robot at this level
            reflex = match("stop", "message")
            assert reflex is not None and reflex.kind is ReflexKind.STOP
            before = client.count()
            es.fire("governor-test-" + level.name)
            fired += 1
            deadline = time.monotonic() + 3.0
            while client.count() < before + 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.count() >= before + 3, level
            assert rig.gov.capabilities.stop_path_degraded is False
            time.sleep(0.05)  # let the burst end so the next fire starts a fresh one
        assert fired == 4
    finally:
        es.close()


@pytest.mark.wallclock
def test_stop_still_fires_during_the_l3_transition_tick() -> None:
    # STOP issued on the very tick the governor rises to L3 is not delayed by the shed work
    rig = Rig()
    rig.add_shedders()
    client = FakeStopClient()
    es = EmergencyStop(client, count=3, gap_s=0.0)
    try:
        rig.run(UP_S - TICK, pressure_level=4)
        es.fire("transition-tick")
        rig.run(2 * TICK, pressure_level=4)
        assert rig.gov.level is Level.L3
        deadline = time.monotonic() + 3.0
        while client.count() < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.count() >= 3
    finally:
        es.close()


def test_governor_has_no_code_path_shared_with_the_body_or_stop_path() -> None:
    core = ROOT / "src" / "aibrain" / "core"
    banned = ("aibrain.body", "aibrain.mind", "aibrain.memory")
    for name in ("governor.py", "power.py", "pressure.py"):
        tree = ast.parse((core / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for mod in mods:
                assert not mod.startswith(banned), f"{name} imports {mod}"
    for path in (ROOT / "src" / "aibrain" / "body").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "core.governor" not in text and "core import governor" not in text, path.name
