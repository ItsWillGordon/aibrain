"""Supervisor: registry, heartbeat/health watchdog, crash-loop guard, RSS recycling, governor
wiring, the metrics sink and the probes.

Time is a ManualClock ticked like the real loop. A recorded `pmset -g batt` (fixtures/) feeds the
battery parser; shapes the recording does not hold (discharging battery, assertions) are
CONSTRUCTED from the same documented format and say so. The metrics sink is a recording fake:
the private metrics store is not part of this repo.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from aibrain.core.clock import ManualClock
from aibrain.core.config import GovernorCfg
from aibrain.core.governor import Level
from aibrain.core.llm_shed import SHED_FLAG
from aibrain.core.power import SystemPowerReader
from aibrain.core.pressure import (
    ParseError,
    PressureSample,
    ScriptedPressureSource,
    UsageState,
)
from aibrain.core.supervisor import (
    CRASH_DELAYS_S,
    LAUNCHCTL,
    HealthSpec,
    Hooks,
    Registry,
    ServicesError,
    ServiceSpec,
    Supervisor,
    WorkerGroup,
    build_supervisor,
    load_registry,
    load_services,
    parse_health,
    probe_health,
    probe_http_status,
    probe_tcp_held,
    read_heartbeat,
    write_heartbeat,
)

ROOT = Path(__file__).resolve().parents[3]
HEALTHY = Path(__file__).resolve().parent / "fixtures"
REGISTRY_FILE = ROOT / "config" / "services.example.toml"
START_NS = 1_000_000_000_000
UID = 501
CORE_PID = 4242
WORKER_ROW = "worker"  # a snapshot key
BATT_AC = (HEALTHY / "pmset_g_batt.txt").read_text()  # recorded
BATT_DISCHARGING = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=example)\t87%; discharging; 3:12 remaining present: true
"""  # constructed from the documented format
ASSERT_OK = """Assertion status system-wide:
   PreventUserIdleSystemSleep     1
Listed by owning process:
   pid 4242(caffeinate): [0x0000000000000001] 01:23:45 PreventUserIdleSystemSleep named: "caff"
"""  # constructed
ASSERT_MISSING = """Assertion status system-wide:
   PreventUserIdleSystemSleep     0
No assertions.
"""  # constructed


def svc(
    name: str = "core",
    *,
    heartbeat: bool = True,
    health: str = "",
    budget: int = 300,
    recycle: str = "never",
    enabled: bool = True,
    grace: float = 5.0,
) -> ServiceSpec:
    return ServiceSpec(
        name=name,
        label=f"dev.aibrain.svc-{name}",
        plist=f"ops/launchd/dev.aibrain.svc-{name}.plist",
        health=health,
        heartbeat=heartbeat,
        rss_budget_mb=budget,
        recycle=recycle,
        enabled=enabled,
        grace_s=grace,
    )


class RecMetrics:
    """Recording stand-in for the metrics sink the supervisor may be given."""

    def __init__(self) -> None:
        self.incidents: list[tuple[str, str, str, Any]] = []
        self.samples: list[tuple[str, float]] = []
        self.ticks = 0

    def incident(self, level: str, svc: str, msg: str, data: Any = None) -> None:
        self.incidents.append((level, svc, msg, data))

    def sample(self, name: str, value: float) -> None:
        self.samples.append((name, float(value)))

    def tick(self) -> None:
        self.ticks += 1


class Flaky:
    """A pressure source that can be told to fail like an unreadable vm_stat."""

    def __init__(self) -> None:
        self.inner = ScriptedPressureSource([PressureSample()])
        self.fail: Exception | None = None
        self.reads = 0

    def set(self, sample: PressureSample) -> None:
        self.inner.set(sample)

    def read(self) -> PressureSample:
        self.reads += 1
        if self.fail is not None:
            raise self.fail
        return self.inner.read()


class Rig:
    def __init__(
        self,
        tmp_path: Path,
        services: Sequence[ServiceSpec] = (),
        *,
        with_metrics: bool = False,
    ) -> None:
        self.clock = ManualClock(START_NS)
        self.state = tmp_path / "state"
        self.data = tmp_path / "data"
        self.state.mkdir(exist_ok=True)
        self.data.mkdir(exist_ok=True)
        self.execs: list[tuple[str, ...]] = []
        self.kick_code = 0
        self.kick_block_s = 0.0
        self.notices: list[tuple[str, dict[str, str]]] = []
        self.notify_ok = True  # False: the notice could not be queued
        self.health_ok: dict[int, bool] = {}
        self.procs: dict[int, tuple[float, float]] = {}
        self.batt_text = BATT_AC
        self.assert_text = ASSERT_OK
        self.idle = False
        self.usage = UsageState.GREEN
        self.worker_groups: list[WorkerGroup] = []
        self.pressure = Flaky()
        self.metrics: RecMetrics | None = RecMetrics() if with_metrics else None
        hooks = Hooks(
            exec=self._exec,
            health=self._health,
            proc=lambda pid: self.procs.get(pid),
            worker=lambda: list(self.worker_groups),
            notify=self._notify,
            idle_docked=lambda: self.idle,
            usage=lambda: self.usage,
        )
        self.sup: Supervisor = build_supervisor(
            Registry(tuple(services)),
            clock=self.clock,
            state_dir=self.state,
            data_root=self.data,
            pressure=self.pressure,
            hooks=hooks,
            metrics=self.metrics,
            sample_s=5.0,
            uid=UID,
            power_reader=SystemPowerReader(runner=self._pmset),
        )

    # fakes -----------------------------------------------------------------------------------

    def _exec(self, argv: Sequence[str], timeout: float) -> tuple[int, str]:
        self.execs.append(tuple(argv))
        if argv[0] == LAUNCHCTL and argv[1] == "kickstart":
            self.clock.advance(self.kick_block_s)  # a kickstart that hangs until its timeout
            hb = read_heartbeat(self.state / "hb" / argv[3].rsplit(".", 1)[-1].removeprefix("svc-"))
            if hb is not None and hb[1] is not None:
                self.procs.pop(hb[1], None)  # kickstart -k kills the running process
            return self.kick_code, ""
        return 0, ""

    def _notify(self, key: str, args: Mapping[str, str]) -> bool:
        self.notices.append((key, dict(args)))
        return self.notify_ok

    def _health(self, spec: HealthSpec, root: Path) -> bool:
        return self.health_ok.get(spec.port, True)

    def _pmset(self, argv: Sequence[str]) -> str:
        return self.batt_text if "batt" in argv else self.assert_text

    # driving ---------------------------------------------------------------------------------

    def beat(self, name: str = "core", pid: int = CORE_PID) -> None:
        write_heartbeat(self.state, name, pid)
        t = self.clock.time_ns() / 1e9
        os.utime(self.state / "hb" / name, (t, t))

    def tick(self, dt: float = 5.0) -> None:
        self.clock.advance(dt)
        self.sup.tick()

    def run(self, seconds: float, dt: float = 5.0, each: Callable[[], None] | None = None) -> None:
        """Advance in steps of dt; `each` (a heartbeat, a process reading) runs at the new time."""
        for _ in range(int(seconds / dt)):
            self.clock.advance(dt)
            if each is not None:
                each()
            self.sup.tick()

    def kicks(self) -> list[tuple[str, ...]]:
        return [e for e in self.execs if len(e) > 1 and e[1] == "kickstart"]

    @property
    def now_s(self) -> float:
        return (self.clock.monotonic_ns() - START_NS) / 1e9

    def level(self) -> Level:
        return self.sup._governor.level  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------


def test_repo_registry_loads_and_is_loopback_only() -> None:
    reg = load_registry(REGISTRY_FILE)
    by_name = {s.name: s for s in reg.services}
    assert {"core", "host", "bridge", "caffeinate"} <= {n for n, s in by_name.items() if s.enabled}
    assert not by_name["mcp"].enabled and by_name["llm"].enabled
    for s in reg.services:
        spec = s.health_spec
        assert spec.kind in ("none", "http", "tcp", "unix", "flag")
        if spec.kind in ("http", "tcp"):
            assert spec.host in ("127.0.0.1", "localhost")
            assert 47100 <= spec.port <= 47199  # the project port range
        assert not Path(s.plist).is_absolute() and ".." not in Path(s.plist).parts
        assert s.label.startswith("dev.aibrain.")
    assert by_name["core"].health_spec == HealthSpec("http", "127.0.0.1", 47113, "/health")
    assert by_name["bridge"].health_spec == HealthSpec("tcp", "127.0.0.1", 47178)
    assert by_name["bridge"].recycle == "never"
    assert load_services(REGISTRY_FILE) == reg.services


def test_caffeinate_is_listed_but_not_judged() -> None:
    caf = next(s for s in load_registry(REGISTRY_FILE).services if s.name == "caffeinate")
    assert caf.enabled and not caf.watched


@pytest.mark.parametrize(
    "health",
    [
        "http://192.0.2.1:47113/health",  # not loopback
        "http://0.0.0.0:47113/health",
        "tcp://example.invalid:47178",
        "https://127.0.0.1:47113/",
        "http://127.0.0.1/health",  # no port
        "unix:/abs/path.sock",
        "unix:../escape.sock",
        "unix:",
        "ftp://127.0.0.1:21/",
    ],
)
def test_parse_health_refuses(health: str) -> None:
    with pytest.raises(ServicesError):
        parse_health(health)


def test_parse_health_accepts_each_kind() -> None:
    assert parse_health("") == HealthSpec("none")
    assert parse_health("http://localhost:47127/x?y=1") == HealthSpec(
        "http", "localhost", 47127, "/x?y=1"
    )
    assert parse_health("tcp://127.0.0.1:47178") == HealthSpec("tcp", "127.0.0.1", 47178)
    assert parse_health("unix:run/core.sock") == HealthSpec("unix", path="run/core.sock")


GOOD = """
[[service]]
name = "core"
label = "dev.aibrain.brain"
plist = "ops/launchd/dev.aibrain.brain.plist"
heartbeat = true
health = ""
rss_budget_mb = 100
recycle = "growth"
"""


def write_toml(tmp: Path, text: str) -> Path:
    p = tmp / "services.toml"
    p.write_text(text)
    return p


def test_registry_minimal_file_loads(tmp: Path) -> None:
    reg = load_registry(write_toml(tmp, GOOD))
    assert reg.services[0].grace_s == 30.0 and reg.services[0].enabled


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[[service]]\nname = 1\n",
        GOOD + 'extra = "x"\n',
        GOOD.replace('"growth"', '"sometimes"'),
        GOOD.replace('"dev.aibrain.brain"', '"com.example.core"'),
        GOOD.replace('"core"', '"Core"', 1),
        GOOD.replace("100", "true"),
        GOOD.replace("100", "0"),
        GOOD.replace('"ops/launchd/dev.aibrain.brain.plist"', '"/etc/x.plist"'),
        GOOD.replace('"ops/launchd/dev.aibrain.brain.plist"', '"../x.plist"'),
        GOOD + "grace_s = 9999\n",
        GOOD + 'enabled = "yes"\n',
        GOOD + GOOD,  # duplicate name
        "this is not toml [",
    ],
)
def test_registry_refuses_bad_files(tmp: Path, text: str) -> None:
    with pytest.raises(ServicesError):
        load_registry(write_toml(tmp, text))


def test_registry_missing_file() -> None:
    with pytest.raises(ServicesError):
        load_registry("/nonexistent/services.toml")


# ---------------------------------------------------------------------------------------------
# heartbeat files
# ---------------------------------------------------------------------------------------------


def test_heartbeat_roundtrip_and_garbage(tmp: Path) -> None:
    write_heartbeat(tmp, "core", 4321)
    got = read_heartbeat(tmp / "hb" / "core")
    assert got is not None and got[1] == 4321 and got[0] > 0
    write_heartbeat(tmp, "host")
    host = read_heartbeat(tmp / "hb" / "host")
    assert host is not None and host[1] == os.getpid()
    for junk in ("", "abc\n", "-5\n", "0\n", "99999999999\n"):
        (tmp / "hb" / "core").write_text(junk)
        got = read_heartbeat(tmp / "hb" / "core")
        assert got is not None and got[1] is None
    assert read_heartbeat(tmp / "hb" / "absent") is None


@pytest.mark.parametrize("name", ["", "../x", "Core", "a b", "x" * 40, "1x"])
def test_heartbeat_refuses_bad_names(tmp: Path, name: str) -> None:
    with pytest.raises(ValueError):
        write_heartbeat(tmp, name)


# ---------------------------------------------------------------------------------------------
# watchdog: one test per verdict
# ---------------------------------------------------------------------------------------------


def test_fresh_heartbeat_and_health_is_ok_and_never_kicked(tmp: Path) -> None:
    rig = Rig(tmp, [svc(health="http://127.0.0.1:47113/health")])
    for _ in range(40):
        rig.beat()
        rig.tick()
    assert rig.sup.service("core").state == "ok"
    assert rig.kicks() == []


def test_missing_heartbeat_is_starting_during_grace_then_stale_and_kicked(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    rig.run(25)
    assert rig.sup.service("core").state == "starting" and rig.kicks() == []
    rig.tick()  # t = 30: grace over, no heartbeat ever
    assert rig.sup.service("core").state == "stale"
    assert rig.kicks() == [(LAUNCHCTL, "kickstart", "-k", f"gui/{UID}/dev.aibrain.svc-core")]
    assert rig.sup.service("core").reason == "heartbeat_stale"


def test_heartbeat_age_boundary_is_three_intervals(tmp: Path) -> None:
    (tmp / "a").mkdir()
    at_limit = Rig(tmp / "a", [svc(grace=0.0)])
    at_limit.clock.advance(100)
    at_limit.beat()
    at_limit.clock.advance(15.0)  # exactly 3 x 5 s: not yet stale
    at_limit.sup.tick()
    assert at_limit.sup.service("core").state == "ok" and at_limit.kicks() == []
    (tmp / "b").mkdir()
    over = Rig(tmp / "b", [svc(grace=0.0)])
    over.clock.advance(100)
    over.beat()
    over.clock.advance(16.0)  # 16 s old
    over.sup.tick()
    assert over.sup.service("core").state == "stale"
    assert len(over.kicks()) == 1


def test_three_failed_health_checks_in_a_row_kick_and_one_success_resets(tmp: Path) -> None:
    rig = Rig(tmp, [svc(heartbeat=False, health="tcp://127.0.0.1:47178", grace=0.0)])
    rig.health_ok[47178] = False
    rig.tick()
    rig.tick()
    assert rig.sup.service("core").state == "ok" and rig.kicks() == []  # 2 failures
    rig.health_ok[47178] = True
    rig.tick()  # success resets the count
    rig.health_ok[47178] = False
    rig.tick()
    rig.tick()
    assert rig.kicks() == []  # 2 again
    rig.tick()  # third in a row
    assert rig.sup.service("core").state == "unhealthy"
    assert rig.sup.service("core").reason == "health_failed"
    assert len(rig.kicks()) == 1


def test_a_start_grace_follows_every_kick(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    rig.run(30)  # first kick at t = 30
    assert len(rig.kicks()) == 1
    rig.run(25)  # still inside the new grace window
    assert len(rig.kicks()) == 1 and rig.sup.service("core").state == "starting"
    rig.run(10)
    assert len(rig.kicks()) == 2


def _healthy_core(rig: Rig, pid: int = CORE_PID, seconds: float = 30) -> None:
    rig.procs[pid] = (50.0, 1.0)
    rig.run(seconds, each=lambda: rig.beat(pid=pid))


def _external_restart(rig: Rig, pid: int = CORE_PID) -> None:
    """The owner's `kickstart -k`, real shape: the old process is gone, its heartbeat file stays
    (old pid, old mtime), and the supervisor's next check comes 20 s after the last beat."""
    rig.procs.pop(pid, None)
    rig.clock.advance(20)
    rig.sup.tick()


def test_external_restart_with_new_pid_is_never_kicked_by_the_supervisor(tmp: Path) -> None:
    # Seen live: the file kept the dead pid and > 15 s old; the new pid's first beat comes
    # a few seconds later. The old code kicked at the first check and killed the new core.
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)
    _external_restart(rig)
    assert rig.sup.service("core").state == "starting" and rig.kicks() == []
    rig.run(5)
    new_pid = CORE_PID + 1
    rig.procs[new_pid] = (50.0, 1.0)
    rig.run(120, each=lambda: rig.beat(pid=new_pid))
    assert rig.kicks() == [] and rig.sup.service("core").state == "ok"


def test_four_hang_kicks_in_ten_minutes_are_not_a_crash_loop(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    pid = CORE_PID
    _healthy_core(rig, pid, 10)  # pid stays alive in procs, then it hangs
    for n in range(1, 5):
        for _ in range(40):
            rig.run(5)
            if len(rig.kicks()) == n:
                break
        assert len(rig.kicks()) == n and pid not in rig.procs  # the kick killed it
        pid = CORE_PID + n
        rig.procs[pid] = (50.0, 1.0)
        rig.run(10, each=lambda p=pid: rig.beat(pid=p))
    assert crash_notices(rig) == [] and len(rig.sup.service("core").starts) == 4


def test_new_core_that_beats_once_and_hangs_is_kicked_within_grace_plus_ten(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)
    _external_restart(rig)  # dead pid noticed at T, grace to T + 30
    rig.run(25)
    assert rig.kicks() == []
    rig.procs[CORE_PID + 1] = (50.0, 1.0)
    rig.beat(pid=CORE_PID + 1)  # one beat at T + 25, then it hangs
    rig.run(20)  # T + 45: stale since T + 40, the grace must not have been extended
    assert len(rig.kicks()) == 1


def test_core_that_crashes_every_20_s_still_raises_the_crash_loop_notice(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)
    dead = CORE_PID
    for i in range(1, 9):  # launchd respawns it, it beats for 5 s, then it dies again
        _external_restart(rig, dead)
        dead = CORE_PID + i
        rig.procs[dead] = (50.0, 1.0)
        rig.run(5, each=lambda pid=dead: rig.beat(pid=pid))
    assert len(crash_notices(rig)) == 1 and len(rig.kicks()) >= 1


def test_new_heartbeat_pid_with_stale_heartbeat_gets_the_grace(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)
    rig.procs.pop(CORE_PID, None)
    rig.clock.advance(40)  # the old file is stale; a respawn writes a new pid, then stalls
    rig.beat(pid=CORE_PID + 1)
    rig.clock.advance(20)
    rig.sup.tick()
    assert rig.kicks() == [] and rig.sup.service("core").state == "starting"


def test_service_that_stays_down_after_an_external_restart_is_kicked_after_the_grace(
    tmp: Path,
) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)
    _external_restart(rig)
    rig.run(25)
    assert rig.kicks() == []
    rig.run(10)
    assert len(rig.kicks()) == 1 and rig.sup.service("core").reason == "heartbeat_stale"


def test_hung_service_with_a_live_pid_is_still_kicked(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])
    _healthy_core(rig)  # pid stays alive in procs, heartbeat stops
    rig.run(10)
    assert rig.kicks() == []
    rig.run(15)
    assert len(rig.kicks()) == 1 and rig.sup.service("core").state in ("stale", "starting")


def test_kickstart_timeout_is_restart_in_progress_not_a_second_kick(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=30.0)])  # never beats
    rig.kick_code, rig.kick_block_s = -1, 10.0
    rig.run(30)  # first kick at t = 30; the call returns at t = 40
    assert len(rig.kicks()) == 1
    rig.run(25)  # t = 65: still inside the grace that runs from t = 40
    assert len(rig.kicks()) == 1
    assert rig.sup.service("core").restarts == 1
    rig.run(15)  # past t = 70
    assert len(rig.kicks()) == 2  # still counts toward the crash-loop window
    assert len(rig.sup.service("core").starts) == 2


def test_disabled_and_unwatched_services_are_never_kicked(tmp: Path) -> None:
    rig = Rig(
        tmp,
        [
            svc("llm", enabled=False, heartbeat=True, grace=0.0),
            svc("caffeinate", heartbeat=False, health="", grace=0.0),
        ],
    )
    rig.run(300)
    assert rig.kicks() == []
    assert rig.sup.service("llm").state == "disabled"
    assert rig.sup.service("caffeinate").state == "unwatched"


# state/llm-shed (aibrain.core.llm_shed) is an intended stop of the llm --------------------------

LLM_HEALTH = "http://127.0.0.1:47149/health"


def llm_rig(tmp: Path) -> Rig:
    rig = Rig(tmp, [svc("llm", heartbeat=False, health=LLM_HEALTH, grace=120.0)])
    rig.health_ok[47149] = False  # a shed server does not answer
    return rig


@pytest.fixture
def memory_state(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Keep governor.json in memory: thousands of ticks stay off the disk.

    The real atomic write is still exercised by the short tests that read state/governor.json."""
    from aibrain.core import governor as governor_mod

    sink: dict[str, Any] = {}
    monkeypatch.setattr(
        governor_mod, "_atomic_write_json", lambda path, data: sink.__setitem__(str(path), data)
    )
    return sink


def shed_flag(rig: Rig) -> Path:
    return rig.state / SHED_FLAG  # tmp_path only: never a real state folder


def to_l3(rig: Rig) -> None:
    rig.pressure.set(PressureSample(pressure_level=4))
    rig.run(90)
    assert rig.level() is Level.L3


def test_shed_flag_at_l3_means_no_kick_no_count_no_alert(tmp: Path) -> None:
    rig = llm_rig(tmp)
    to_l3(rig)
    shed_flag(rig).write_text("governor L3\n", encoding="utf-8")
    rig.run(3000)
    llm = rig.sup.service("llm")
    assert rig.kicks() == [] and rig.notices == [("governor.l3", {"level": "L3"})]
    assert llm.state == "shed" and llm.restarts == 0 and len(llm.starts) == 0 and not llm.in_loop
    assert rig.sup.snapshot["services"][0]["state"] == "shed"


def test_without_the_flag_the_same_dead_llm_is_kicked(tmp: Path) -> None:
    rig = llm_rig(tmp)
    rig.run(150)  # grace 120 s, then three failed checks
    assert len(rig.kicks()) >= 1  # the control for the shed tests: the flag is what stops it


def test_removing_the_flag_resumes_health_with_a_fresh_start_grace(tmp: Path) -> None:
    rig = llm_rig(tmp)
    to_l3(rig)
    shed_flag(rig).write_text("governor L3\n", encoding="utf-8")
    rig.run(600)
    shed_flag(rig).unlink()  # restore(): flag removed, then the llm is kickstarted
    rig.tick()
    assert rig.sup.service("llm").state != "shed"
    rig.run(100)  # still inside the 120 s grace of the restore's start (3 failed checks, no kick)
    assert rig.kicks() == [] and rig.sup.service("llm").state == "starting"
    rig.run(40)  # grace over and still dead: the watchdog is back and kicks
    assert len(rig.kicks()) == 1
    rig.health_ok[47149] = True
    rig.run(200)
    assert rig.sup.service("llm").state == "ok"


def test_flag_left_behind_below_l3_is_alerted_not_silenced_and_never_kicked(
    tmp: Path, memory_state: dict[str, Any]
) -> None:
    rig = llm_rig(tmp)
    shed_flag(rig).write_text("governor L3\n", encoding="utf-8")
    rig.run(500)  # the governor's restore may lag a tick or two: quiet for 10 minutes
    assert rig.notices == [] and rig.sup.service("llm").state == "shed"
    rig.run(150)
    stale = [n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"]
    assert stale == [("supervisor.llm_shed_stale", {"service": "llm", "level": "L0"})]
    assert rig.sup.service("llm").state == "shed_stale"
    rig.run(21000)  # under the 6 h re-alert gap: still one notice
    assert len([n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"]) == 1
    rig.run(1000)  # past 6 h: it speaks again
    assert len([n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"]) == 2
    assert rig.kicks() == [] and rig.sup.service("llm").restarts == 0
    shed_flag(rig).unlink()  # the owner clears it: health resumes after the grace
    rig.run(300)
    assert len(rig.kicks()) >= 1 and rig.sup.service("llm").state != "shed_stale"


def test_flag_at_l3_that_lasts_for_hours_stays_silent_until_the_level_falls(
    tmp: Path, memory_state: dict[str, Any]
) -> None:
    rig = llm_rig(tmp)
    to_l3(rig)
    shed_flag(rig).write_text("governor L3\n", encoding="utf-8")
    rig.run(20000)
    assert rig.level() is Level.L3
    assert [n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"] == []
    assert rig.kicks() == []


def test_shed_flag_never_shields_another_service(tmp: Path) -> None:
    rig = Rig(tmp, [svc("core", grace=30.0)])  # never beats
    shed_flag(rig).write_text("governor L3\n", encoding="utf-8")
    rig.run(60)
    assert len(rig.kicks()) >= 1 and rig.sup.service("core").state != "shed"


def test_health_only_service_has_no_heartbeat_age(tmp: Path) -> None:
    rig = Rig(tmp, [svc("bridge", heartbeat=False, health="tcp://127.0.0.1:47178")])
    rig.run(60)
    assert rig.sup.service("bridge").hb_age_s is None and rig.kicks() == []


# ---------------------------------------------------------------------------------------------
# crash-loop guard
# ---------------------------------------------------------------------------------------------


def run_logging_kicks(rig: Rig, seconds: float) -> list[float]:
    times: list[float] = []
    for _ in range(int(seconds / 5)):
        before = len(rig.kicks())
        rig.tick()
        if len(rig.kicks()) > before:
            times.append(rig.now_s)
    return times


def gaps(xs: Sequence[float]) -> list[float]:
    return [b - a for a, b in zip(xs, xs[1:], strict=False)]  # noqa: RUF007 (pairwise needs 3.10 and this file must import on 3.9)


def crash_notices(rig: Rig) -> list[tuple[str, dict[str, str]]]:
    return [n for n in rig.notices if n[0] == "supervisor.crash_loop"]


def test_crash_loop_delays_escalate_and_notify_once(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=5.0)])  # never beats: always stale
    times = run_logging_kicks(rig, 4500)
    # six quick starts, then 30 s, 2 m, 10 m, 30 m, 30 m
    assert times == [5, 10, 15, 20, 25, 30, 60, 180, 780, 2580, 4380]
    assert gaps(times[5:]) == [30, 120, 600, 1800, 1800]
    assert CRASH_DELAYS_S == (30.0, 120.0, 600.0, 1800.0)
    notes = crash_notices(rig)
    assert len(notes) == 1 and notes[0][1]["service"] == "core"


def test_status_shows_crash_loop_wait(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=5.0)])
    run_logging_kicks(rig, 40)  # six starts, now waiting 30 s
    entry = rig.sup.snapshot["services"][0]
    assert entry["state"] == "crash_loop" and entry["next_retry_s"] > 0


def test_five_starts_in_ten_minutes_is_not_a_crash_loop(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=130.0)])
    times = run_logging_kicks(rig, 1200)
    assert len(times) >= 8
    assert rig.notices == []
    assert set(gaps(times)) == {130.0}  # never delayed


def test_crash_loop_clears_after_ten_healthy_minutes_and_can_notify_again(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=5.0)])
    run_logging_kicks(rig, 40)
    assert len(crash_notices(rig)) == 1
    rig.run(120)  # wait out the first delay with no heartbeat
    assert rig.sup.service("core").in_loop
    rig.run(700, each=rig.beat)  # healthy for more than ten minutes
    assert not rig.sup.service("core").in_loop
    kicks_before = len(rig.kicks())
    run_logging_kicks(rig, 60)  # fails again: immediate kicks, no leftover delay
    assert len(rig.kicks()) >= kicks_before + 6
    assert len(crash_notices(rig)) == 2


# ---------------------------------------------------------------------------------------------
# RSS recycling by growth
# ---------------------------------------------------------------------------------------------


def grow_rig(tmp: Path, rss_at: Callable[[float], float], **kw: Any) -> Rig:
    rig = Rig(tmp, [svc(recycle=kw.pop("recycle", "growth"), budget=kw.pop("budget", 1000))])
    rig.idle = kw.pop("idle", True)

    def each() -> None:
        rig.beat()
        rig.procs[CORE_PID] = (rss_at(rig.now_s), 1.0)

    rig.run(kw.pop("seconds", 9000), dt=60.0, each=each)
    return rig


def ramp(t: float) -> float:
    # flat for an hour, then +100 MB per hour
    return 100.0 if t <= 3600 else 100.0 + 100.0 * (t - 3600) / 3600


def test_growth_recycles_when_idle_and_docked(tmp: Path) -> None:
    rig = grow_rig(tmp, ramp, seconds=5400)
    assert ("core", "rss_growth") in rig.sup.kickstarts
    first = rig.sup.service("core").recycled_ns
    assert first is not None
    when = (first - START_NS) / 1e9
    assert 4620 <= when <= 4800  # about 18 minutes into the ramp: more than 1.3x the baseline
    assert rig.sup.service("core").restarts == 1


def test_growth_does_not_recycle_while_engaged(tmp: Path) -> None:
    rig = grow_rig(tmp, ramp, idle=False)
    assert rig.kicks() == []


def test_flat_rss_is_never_recycled_by_clock(tmp: Path) -> None:
    assert grow_rig(tmp, lambda t: 120.0, seconds=3 * 3600).kicks() == []


def test_slope_without_ratio_is_not_a_recycle(tmp: Path) -> None:
    # +8 MB/h is above the 5 MB/h slope but only 2 % above the baseline
    assert grow_rig(tmp, lambda t: 400.0 + 8.0 * t / 3600, seconds=3 * 3600).kicks() == []


def test_ratio_without_slope_is_not_a_recycle(tmp: Path) -> None:
    # 1 MB to 2 MB is 2x the baseline but only 0.5 MB/h
    rig = grow_rig(tmp, lambda t: 1.0 if t <= 3600 else 2.0, seconds=3 * 3600 + 1800)
    assert rig.kicks() == []


def test_recycle_policy_never_is_respected(tmp: Path) -> None:
    assert grow_rig(tmp, ramp, recycle="never").kicks() == []


def test_over_budget_recycles_only_when_idle(tmp: Path) -> None:
    (tmp / "idle").mkdir()
    (tmp / "busy").mkdir()
    idle = grow_rig(tmp / "idle", lambda t: 350.0, budget=300, seconds=120)
    assert ("core", "rss_over_budget") in idle.sup.kickstarts
    busy = grow_rig(tmp / "busy", lambda t: 350.0, budget=300, idle=False, seconds=120)
    assert busy.kicks() == []


def test_recycle_happens_once_per_half_hour(tmp: Path) -> None:
    rig = grow_rig(tmp, lambda t: 350.0, budget=300, seconds=1500)
    assert len(rig.kicks()) == 1  # still over budget, but that is the governor's problem now


def test_rss_over_budget_flag_for_the_governor(tmp: Path) -> None:
    # engaged: no recycle possible. The flag rises only after ten minutes over budget.
    rig = Rig(tmp, [svc(budget=300, recycle="growth")])

    def each() -> None:
        rig.beat()
        rig.procs[CORE_PID] = (350.0, 1.0)

    rig.run(540, dt=60.0, each=each)
    assert not rig.sup.rss_over_budget(rig.clock.monotonic_ns())
    rig.run(120, dt=60.0, each=each)
    assert rig.sup.rss_over_budget(rig.clock.monotonic_ns())
    rig.run(120, dt=5.0, each=each)
    assert rig.level() is Level.L3  # the governor saw rss_over_budget


def test_rss_over_budget_flag_after_a_recycle_and_clears_when_under(tmp: Path) -> None:
    rig = Rig(tmp, [svc(budget=300, recycle="growth")])
    rig.idle = True
    rss = {"v": 350.0}

    def each() -> None:
        rig.beat()
        rig.procs[CORE_PID] = (rss["v"], 1.0)

    rig.run(120, dt=60.0, each=each)
    assert rig.sup.service("core").recycled_ns is not None
    assert rig.sup.rss_over_budget(rig.clock.monotonic_ns())  # over again right after a recycle
    rss["v"] = 120.0  # the recycled process came back small
    rig.run(120, dt=60.0, each=each)
    assert not rig.sup.rss_over_budget(rig.clock.monotonic_ns())


# ---------------------------------------------------------------------------------------------
# governor wiring
# ---------------------------------------------------------------------------------------------


def test_pressure_level_4_reaches_l3_and_writes_the_state_file(tmp: Path) -> None:
    rig = Rig(tmp)
    rig.pressure.set(PressureSample(pressure_level=4))
    rig.run(50)
    assert rig.level() is Level.L0  # not yet: 60 s hold
    rig.run(30)
    assert rig.level() is Level.L3
    doc = json.loads((rig.state / "governor.json").read_text())
    assert doc["level"] == "L3" and doc["capabilities"]["llama_loaded"] is False
    assert doc["capabilities"]["stop_path_degraded"] is False
    assert ("governor.l3", {"level": "L3"}) in rig.notices


def test_unreadable_pressure_input_skips_the_tick_for_every_failure_kind(tmp: Path) -> None:
    rig = Rig(tmp)
    rig.pressure.set(PressureSample(pressure_level=4))
    errors: list[Exception] = [
        ParseError("vm_stat shape"),
        OSError("vm_stat exited 1"),
        subprocess.TimeoutExpired("vm_stat", 3.0),
        ValueError("bad"),
    ]
    for exc in errors:
        rig.pressure.fail = exc
        rig.run(100)  # far longer than the 60 s hold: nothing may be observed
    assert rig.sup.read_errors == 4 * 20
    assert rig.level() is Level.L0
    assert not (rig.state / "governor.json").exists()
    rig.pressure.fail = None
    rig.run(70)
    assert rig.level() is Level.L3 and (rig.state / "governor.json").exists()


def test_on_battery_over_ten_minutes_feeds_l2_and_notifies_once(tmp: Path) -> None:
    rig = Rig(tmp)
    rig.batt_text = BATT_DISCHARGING
    rig.run(590)
    assert rig.level() is Level.L0 and rig.notices == []
    rig.run(150)  # past 10 minutes on battery, then the 60 s hold
    assert rig.level() is Level.L2
    assert [k for k, _ in rig.notices if k == "power.on_battery"] == ["power.on_battery"]
    rig.run(300)
    assert len([k for k, _ in rig.notices if k == "power.on_battery"]) == 1
    rig.batt_text = BATT_AC
    rig.run(600)  # clear signals fall one level per 120 s
    assert rig.level() is Level.L0


@pytest.mark.parametrize(
    ("usage", "expected"),
    [(UsageState.GREEN, Level.L0), (UsageState.AMBER, Level.L1), (UsageState.RED, Level.L3)],
)
def test_usage_state_reaches_the_governor(tmp: Path, usage: UsageState, expected: Level) -> None:
    rig = Rig(tmp)
    rig.usage = usage
    rig.run(90)
    assert rig.level() is expected


def test_governor_announcements_are_forwarded_as_notices(tmp: Path) -> None:
    rig = Rig(tmp)
    rig.usage = UsageState.AMBER
    rig.run(90)
    assert ("governor.l1", {"level": "L1"}) in rig.notices


def test_a_failing_job_does_not_stop_the_others(tmp: Path) -> None:
    rig = Rig(tmp, [svc(heartbeat=False, health="tcp://127.0.0.1:47178")])

    def boom(spec: HealthSpec, root: Path) -> bool:
        raise RuntimeError("probe blew up")

    rig.sup._hooks.health = boom  # pyright: ignore[reportPrivateUsage]
    rig.run(20)
    assert rig.sup.job_errors >= 1
    assert (rig.state / "governor.json").exists()  # the sampler job still ran
    assert rig.sup.snapshot["services"][0]["name"] == "core"


# ---------------------------------------------------------------------------------------------
# keep-awake assertion, worker row, snapshot, metrics
# ---------------------------------------------------------------------------------------------


def incident_msgs(rig: Rig, svc_name: str = "supervisor") -> list[str]:
    assert rig.metrics is not None
    return [msg for _, s, msg, _ in rig.metrics.incidents if s == svc_name]


def sample_values(rig: Rig, key: str) -> list[float]:
    assert rig.metrics is not None
    return [v for k, v in rig.metrics.samples if k == key]


def test_missing_keep_awake_assertion_is_recorded_once(tmp: Path) -> None:
    rig = Rig(tmp, with_metrics=True)
    rig.assert_text = ASSERT_MISSING
    rig.run(300)
    assert rig.sup.snapshot["mac"]["caffeinate"] is False
    assert len([m for m in incident_msgs(rig) if m.startswith("keep-awake")]) == 1
    rig.assert_text = ASSERT_OK
    rig.run(120)
    assert rig.sup.snapshot["mac"]["caffeinate"] is True


def test_worker_row_resident_and_none(tmp: Path) -> None:
    rig = Rig(tmp, with_metrics=True)
    rig.run(65)
    assert rig.sup.snapshot[WORKER_ROW] == {"resident": False}
    (rig.state / "worker_purpose").write_text("weekly consolidation\nsecond line\n")
    rig.worker_groups = [WorkerGroup(77, 310.0, 12.0, 2), WorkerGroup(88, 90.0, 3.0, 1)]
    rig.run(65)
    worker = rig.sup.snapshot[WORKER_ROW]
    assert worker["resident"] and worker["rss_mb"] == 400.0 and worker["cpu"] == 15.0
    assert worker["purpose"] == "weekly consolidation"
    rows = sample_values(rig, "worker_rss_mb")
    assert rows[0] == 0.0 and rows[-1] == 400.0


def test_snapshot_is_replaced_not_mutated(tmp: Path) -> None:
    rig = Rig(tmp, [svc(heartbeat=False)])
    rig.tick()
    first = rig.sup.snapshot
    frozen = json.dumps(first, sort_keys=True, default=str)
    rig.tick()
    assert rig.sup.snapshot is not first
    assert json.dumps(first, sort_keys=True, default=str) == frozen
    assert set(rig.sup.snapshot) >= {"ts", "services", "governor", "mac", "worker"}


def test_metrics_samples_and_restart_incident(tmp: Path) -> None:
    rig = Rig(tmp, [svc(grace=5.0)], with_metrics=True)
    rig.procs[CORE_PID] = (88.0, 2.5)
    rig.run(70, each=rig.beat)
    rig.run(40)  # stop beating: stale, kicked
    assert rig.kicks()
    assert rig.metrics is not None
    keys = {k for k, _ in rig.metrics.samples}
    assert {
        "svc.core.rss_mb",
        "svc.core.cpu",
        "mac.compressor_mb",
        "mac.swap_used_mb",
        "mac.pressure_level",
        "governor.level",
        "worker_rss_mb",
        "worker_cpu",
    } <= keys
    assert rig.metrics.ticks >= 1
    msgs = incident_msgs(rig)
    assert any(m.startswith("restart core: heartbeat_stale") for m in msgs)


# ---------------------------------------------------------------------------------------------
# probes against real loopback sockets
# ---------------------------------------------------------------------------------------------


class _OneShot:
    """A tiny server on an ephemeral loopback port that answers a fixed HTTP status."""

    def __init__(self, status: int) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port: int = self.sock.getsockname()[1]
        self.status = status
        self.stop = False
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.2)
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            with conn:
                conn.settimeout(1.0)
                try:
                    conn.recv(4096)
                    conn.sendall(f"HTTP/1.0 {self.status} X\r\nContent-Length: 0\r\n\r\n".encode())
                except OSError:
                    pass

    def close(self) -> None:
        self.stop = True
        self.thread.join(2.0)
        self.sock.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.wallclock
def test_probe_tcp_and_http_against_a_real_listener(tmp: Path) -> None:
    ok, bad, redirect = _OneShot(200), _OneShot(500), _OneShot(302)
    try:
        assert probe_http_status("127.0.0.1", ok.port, "/", 1.0) == 200
        assert probe_http_status("127.0.0.1", redirect.port, "/", 1.0) == 302  # not followed
        assert probe_health(HealthSpec("http", "127.0.0.1", ok.port, "/health"), tmp) is True
        assert probe_health(HealthSpec("http", "127.0.0.1", bad.port, "/health"), tmp) is False
        assert probe_health(HealthSpec("tcp", "127.0.0.1", bad.port), tmp) is True
    finally:
        ok.close()
        bad.close()
        redirect.close()
    dead = free_port()
    assert probe_http_status("127.0.0.1", dead, "/", 0.5) is None
    assert probe_health(HealthSpec("http", "127.0.0.1", dead, "/"), tmp) is False
    assert probe_health(HealthSpec("none"), tmp) is True


def test_probe_unix_socket() -> None:
    short = Path(tempfile.mkdtemp(prefix="ab"))
    path = short / "h.sock"
    if len(os.fsencode(path)) >= 100:
        pytest.skip("temp dir path too long for a unix socket")
    assert not probe_health(HealthSpec("unix", path="h.sock"), short)
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(str(path))
    srv.listen(1)
    try:
        assert probe_health(HealthSpec("unix", path="h.sock"), short)
    finally:
        srv.close()
        path.unlink()
        short.rmdir()


def test_build_supervisor_takes_thresholds_and_state_path(tmp: Path) -> None:
    sup = build_supervisor(
        Registry(()),
        clock=ManualClock(START_NS),
        state_dir=tmp,
        data_root=tmp,
        pressure=Flaky(),
        governor_cfg=GovernorCfg(),
    )
    gov = sup._governor  # pyright: ignore[reportPrivateUsage]
    assert gov.policy.up_after_s == 60.0
    assert gov.book.path == tmp / "shedders.json"


class _Peer:
    """A loopback listener that, per connection, closes at once (a port forwarder with nothing
    behind it), holds it open (a service waiting for the first frame) or writes one byte."""

    def __init__(self, mode: str) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port: int = self.sock.getsockname()[1]
        self.mode = mode
        self.stop = False
        self.conns: list[socket.socket] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.1)
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            if self.mode == "close":
                conn.close()
                continue
            if self.mode == "talk":
                conn.sendall(b"x")
            self.conns.append(conn)

    def close(self) -> None:
        self.stop = True
        self.thread.join(2.0)
        for c in self.conns:
            c.close()
        self.sock.close()


@pytest.mark.wallclock
def test_tcp_health_needs_a_peer_that_holds_the_connection(tmp: Path) -> None:
    closer, holder, talker = _Peer("close"), _Peer("hold"), _Peer("talk")
    try:
        assert not probe_tcp_held("127.0.0.1", closer.port, 1.0)
        assert not probe_health(HealthSpec("tcp", "127.0.0.1", closer.port), tmp)
        assert probe_tcp_held("127.0.0.1", holder.port, 1.0)
        assert probe_health(HealthSpec("tcp", "127.0.0.1", holder.port), tmp)
        assert probe_tcp_held("127.0.0.1", talker.port, 1.0)
    finally:
        closer.close()
        holder.close()
        talker.close()
    assert not probe_tcp_held("127.0.0.1", free_port(), 0.5)
