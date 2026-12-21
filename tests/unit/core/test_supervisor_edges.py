"""The supervisor's error branches and process entry point: registry refusals, the exec/process
probes on real processes, the run loop, job failures that must not stop the others, and `main`
(the supervisor loop replaced; the config, data root and registry file are real). Tmp data roots
only."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from aibrain.core import supervisor as sv
from aibrain.core.clock import ManualClock
from aibrain.core.config import Paths
from aibrain.core.events import Announce, GovernorLevelChanged
from aibrain.core.power import SystemPowerReader
from aibrain.core.pressure import PressureSample, ScriptedPressureSource, UsageState

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_FILE = ROOT / "config" / "services.example.toml"
START_NS = 1_000_000_000_000


# ---- registry refusals ----


def test_parse_health_refuses_a_port_out_of_range() -> None:
    with pytest.raises(sv.ServicesError):
        sv.parse_health("http://127.0.0.1:99999/health")  # urlsplit raises ValueError on .port


def _registry(tmp_path: Path, text: str) -> Path:
    f = tmp_path / "services.toml"
    f.write_text(text)
    return f


SERVICE = """
[[service]]
name = "core"
label = "dev.aibrain.brain"
plist = "ops/launchd/dev.aibrain.brain.plist"
rss_budget_mb = 100
"""


def test_a_health_value_that_is_not_text_is_refused(tmp_path: Path) -> None:
    f = _registry(tmp_path, SERVICE + "health = 5\n")
    with pytest.raises(sv.ServicesError, match="health must be a string"):
        sv.load_registry(f)


def test_a_service_entry_that_is_not_a_table_is_refused(tmp_path: Path) -> None:
    with pytest.raises(sv.ServicesError, match="must be a table"):
        sv.load_registry(_registry(tmp_path, "service = [1]\n"))


# ---- the exec and process probes, on real processes ----


def test_run_exec_returns_code_and_output() -> None:
    code, out = sv.run_exec((sys.executable, "-c", "print('example')"), 20.0)
    assert (code, out.strip()) == (0, "example")


@pytest.mark.wallclock
def test_run_exec_launch_failure_and_timeout_are_minus_one(tmp_path: Path) -> None:
    assert sv.run_exec((str(tmp_path / "no-such-program"),), 5.0) == (-1, "")
    assert sv.run_exec((sys.executable, "-c", "import time; time.sleep(30)"), 0.3) == (-1, "")


def test_the_process_probe_reads_this_process_and_forgets_a_dead_pid() -> None:
    probe = sv.PsutilProbe()
    first = probe(os.getpid())
    assert first is not None and first[0] > 0
    assert probe(os.getpid()) is not None  # the cached Process object is reused
    assert probe(2**31 - 2) is None  # no such process
    assert 2**31 - 2 not in probe._procs


class _Proc:
    def __init__(self, name: str, pid: int, rss: int = 0, error: Exception | None = None) -> None:
        self.info = {"name": name, "pid": pid}
        self._rss = rss
        self._error = error

    def memory_info(self) -> Any:
        if self._error is not None:
            raise self._error
        return SimpleNamespace(rss=self._rss)

    def cpu_percent(self, interval: object = None) -> float:
        return 2.5


def test_worker_groups_sums_per_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    mb = 1024 * 1024
    procs = [
        _Proc(sv.WORKER_PROCESS, os.getpid(), 10 * mb),
        _Proc(sv.WORKER_PROCESS, os.getpid(), 5 * mb),
        _Proc("python", os.getpid(), 99 * mb),  # another process
        _Proc(sv.WORKER_PROCESS, os.getpid(), error=psutil.NoSuchProcess(1)),  # vanished mid-scan
    ]
    monkeypatch.setattr(sv.psutil, "process_iter", lambda attrs=None: iter(procs))
    groups = sv.worker_groups()
    assert len(groups) == 1
    assert (groups[0].procs, groups[0].rss_mb, groups[0].cpu) == (2, 15.0, 5.0)


def test_the_default_hooks_are_inert() -> None:
    hooks = sv.Hooks()
    hooks.notify("example_key", {"k": "v"})  # logs only
    assert hooks.idle_docked() is False  # never recycle unless the core says idle and docked
    assert hooks.usage() is UsageState.GREEN


# ---- the supervisor ----


def build(
    tmp_path: Path, *, runner: Any = None, metrics: Any = None
) -> tuple[sv.Supervisor, Path, ManualClock]:
    clock = ManualClock(START_NS)
    state = tmp_path / "state"
    data = tmp_path / "data"
    state.mkdir()
    data.mkdir()
    reader = SystemPowerReader(runner=runner) if runner is not None else None
    sup = sv.build_supervisor(
        sv.Registry(()),
        clock=clock,
        state_dir=state,
        data_root=data,
        pressure=ScriptedPressureSource([PressureSample()]),
        metrics=metrics,
        sample_s=5.0,
        uid=501,
        power_reader=reader,
    )
    return sup, state, clock


def test_service_lookup_by_name_refuses_an_unknown_name(tmp_path: Path) -> None:
    clock = ManualClock(START_NS)
    spec = sv.ServiceSpec(
        name="core",
        label="dev.aibrain.brain",
        plist="ops/launchd/dev.aibrain.brain.plist",
        health="",
        heartbeat=False,
        rss_budget_mb=100,
        recycle="never",
        enabled=True,
        grace_s=5.0,
    )
    state = tmp_path / "state"
    state.mkdir()
    sup = sv.build_supervisor(
        sv.Registry((spec,)),
        clock=clock,
        state_dir=state,
        data_root=tmp_path,
        pressure=ScriptedPressureSource([PressureSample()]),
    )
    assert sup.service("core").spec is spec
    with pytest.raises(KeyError):
        sup.service("nope")


class _Stop(Exception):
    pass


@pytest.mark.asyncio
async def test_run_ticks_on_a_worker_thread_then_sleeps_the_sample_period() -> None:
    ticks: list[int] = []
    slept: list[float] = []

    class Clock:
        async def sleep(self, s: float) -> None:
            slept.append(s)
            if len(slept) == 2:
                raise _Stop

    ns: Any = SimpleNamespace(tick=lambda: ticks.append(1), _clock=Clock(), sample_s=5.0)
    with pytest.raises(_Stop):
        await sv.Supervisor.run(ns)
    assert (len(ticks), slept) == (2, [5.0, 5.0])


def test_a_metrics_store_that_raises_does_not_stop_the_incident_path() -> None:
    seen: list[str] = []

    def incident(level: str, svc: str, msg: str, data: object) -> None:
        seen.append(msg)
        raise OSError("disk full")

    ns: Any = SimpleNamespace(_metrics=SimpleNamespace(incident=incident))
    sv.Supervisor._incident(ns, "warning", "supervisor", "example")  # must not raise
    assert seen == ["example"]
    no_store: Any = SimpleNamespace(_metrics=None)
    sv.Supervisor._incident(no_store, "warning", "supervisor", "example")


def test_growth_needs_a_reading() -> None:
    ns: Any = SimpleNamespace(rss_mb=None, rss_hist=())
    sup: Any = SimpleNamespace()
    assert sv.Supervisor.growth_exceeded(sup, ns, 0) is False


def test_an_unwritable_governor_file_is_logged_and_the_tick_goes_on(tmp_path: Path) -> None:
    sup, state, clock = build(tmp_path)
    (state / "governor.json").mkdir()  # the file cannot be replaced: an OSError on write
    clock.advance(5)
    sup.tick()
    assert sup.job_errors == 0  # handled inside the job, not by the catch-all
    assert sup.snapshot  # the snapshot of this tick was still published


def test_unreadable_battery_and_assertions_are_logged_not_fatal(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []

    def runner(argv: Sequence[str]) -> str:
        calls.append(argv)
        raise subprocess.SubprocessError("pmset gone")

    sup, _, clock = build(tmp_path, runner=runner)
    clock.advance(5)
    sup.tick()
    assert calls  # both reads were attempted
    assert sup.job_errors == 0
    assert sup._caffeinate is None and sup._power_state is None


def test_unreadable_assertions_value_error_is_also_handled(tmp_path: Path) -> None:
    def runner(argv: Sequence[str]) -> str:
        if "batt" in argv:
            return "Now drawing from 'AC Power'\n"
        raise ValueError("garbled")

    sup, _, clock = build(tmp_path, runner=runner)
    clock.advance(5)
    sup.tick()
    assert sup._caffeinate is None and sup.job_errors == 0


def test_forwarded_announces_reach_the_notifier_and_level_changes_become_incidents() -> None:
    told: list[tuple[str, dict[str, str]]] = []
    incidents: list[str] = []
    log: list[tuple[str, Any]] = [
        (
            "announce",
            Announce(
                ts_ns=1,
                trace_id="example-t1",
                kind="governor",
                text_key="governor_l2",
                args={"level": "L2"},
            ),
        ),
        ("governor", GovernorLevelChanged(ts_ns=2, trace_id="example-t2", level="L2")),
        ("other", object()),
    ]
    bus = SimpleNamespace(log=log)
    ns: Any = SimpleNamespace(
        _bus=bus,
        _hooks=SimpleNamespace(notify=lambda key, args: told.append((key, dict(args)))),
        _incident=lambda level, svc, msg, data=None: incidents.append(msg),
    )
    sv.Supervisor._forward_events(ns)
    assert told == [("governor_l2", {"level": "L2"})]
    assert incidents == ["governor L2"]
    assert bus.log == []  # taken: the next tick does not repeat them


def test_without_a_collecting_bus_nothing_is_forwarded() -> None:
    ns: Any = SimpleNamespace(_bus=None)
    assert sv.Supervisor._forward_events(ns) is None


# ---- the process entry ----


@pytest.fixture
def entry(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """main() over a tmp data root: the supervisor loop is replaced; the config, the registry
    file and the asyncio run are real."""
    short = Path(tempfile.mkdtemp(prefix="ab", dir="/tmp"))  # the socket path must stay short
    paths = Paths.resolve(environ={"AIBRAIN_DATA_ROOT": str(short)})
    paths.config.mkdir(parents=True, exist_ok=True)
    ran: list[str] = []

    async def fake_run() -> None:
        ran.append("run")

    sup = SimpleNamespace(snapshot={}, run=fake_run)
    built: list[dict[str, Any]] = []

    def fake_build(registry: object, **kwargs: Any) -> Any:
        built.append(kwargs)
        return sup

    monkeypatch.setattr(Paths, "resolve", classmethod(lambda cls, *a, **k: paths))
    monkeypatch.setattr(sv, "build_supervisor", fake_build)
    yield SimpleNamespace(paths=paths, ran=ran, built=built, monkeypatch=monkeypatch)
    shutil.rmtree(short, ignore_errors=True)


def test_main_runs_the_supervisor_until_its_loop_ends(entry: SimpleNamespace) -> None:
    assert sv.main(["--services", str(REGISTRY_FILE)]) == 0
    assert entry.ran == ["run"]
    assert entry.built[0]["state_dir"] == entry.paths.state
    assert entry.built[0]["data_root"] == entry.paths.root


def test_main_without_a_services_file_refuses(entry: SimpleNamespace) -> None:
    with pytest.raises(SystemExit) as exc:
        sv.main([])
    assert exc.value.code == 2
    assert entry.built == []


def test_main_keeps_supervising_with_defaults_when_the_config_is_invalid(
    entry: SimpleNamespace,
) -> None:
    (entry.paths.config / "config.toml").write_text("this is [not valid toml\n")
    assert sv.main(["--services", str(REGISTRY_FILE)]) == 0
    assert entry.built[0]["sample_s"] == entry.built[0]["governor_cfg"].sample_s
