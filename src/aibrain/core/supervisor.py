"""dev.aibrain.watch: service watchdog and resource sampler.

Trimmed for publication: the private version also has other private watchers, a restart path
of its own for the robot link, the status page and a metrics store. Those parts are left out
because they describe a private setup or need modules that are not in this repo (the robot link
is private and not part of this repo). Nothing was added except a shorter main(); the rest is the
code that runs, with those parts removed.

One process, stdlib + psutil. `Supervisor.tick()` is synchronous and is the only entry point
that does work; `run()` calls it every `sample_s` on a worker thread. Jobs inside a tick run on
their own cadence:

- every tick: read the Mac (PressureSource.read(); an unreadable input skips the governor for
  that tick), fill on_battery_s from the PowerMonitor, usage and rss_over_budget, call
  Governor.observe and Governor.write_state (state/governor.json);
- every 5 s: heartbeat files state/hb/<svc> (mtime = last progress, first line = pid) and the
  health probe of each enabled service from the registry. Stale (> 3 intervals) or three failed
  health checks in a row, after the start grace, restarts it with `launchctl kickstart -k`. A
  service with fail_s is unhealthy only once its checks have also failed that long in a row.
  More than 5 starts in 10 min is a crash loop: delays 30 s, 2 m, 10 m, 30 m between starts and
  ONE notice. While state/llm-shed exists (the governor's L3 shed, aibrain.core.llm_shed) the
  llm is an intended stop: no health count, no kickstart, no crash-loop count, no alert; a flag
  that outlives the governor's L3 and its restore hold (see SHED_STALE_S) is alerted, never
  silenced. build_supervisor registers that shedder when the registry has an enabled llm, and
  adopts a flag already there at start-up;
- every 60 s: RSS/CPU samples to the optional metrics sink (svc.<name>.rss_mb, svc.<name>.cpu,
  worker_rss_mb, worker_cpu) and RSS recycling by growth (slope > 5 MB/h and > 1.3x the 1 h
  baseline, only when idle and docked, never by clock);
- every 30 s / 60 s: pmset battery and keep-awake assertion.

Everything that touches the machine (exec, sockets, psutil, notices) goes through `Hooks`, so
tests drive the whole thing with a ManualClock and fakes. A reader on another thread only ever
sees the snapshot that `tick()` swaps in.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import http.client
import logging
import os
import re
import signal
import socket
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import psutil

from aibrain.core.bus import Bus, spawn
from aibrain.core.clock import Clock
from aibrain.core.events import Announce, GovernorLevelChanged, ThermalChanged
from aibrain.core.governor import Governor, GovernorPolicy, Level, ShedBook
from aibrain.core.llm_shed import is_shed, register_llm_shedder
from aibrain.core.power import PowerMonitor, PowerState, SystemPowerReader
from aibrain.core.pressure import PressureSample, PressureSource, UsageState

_log = logging.getLogger("aibrain.core.supervisor")
_NS = 1_000_000_000

SERVICE_INTERVAL_S = 5.0
STALE_INTERVALS = 3
HEALTH_FAIL_LIMIT = 3
CRASH_WINDOW_S = 600.0
CRASH_LIMIT = 5  # more than this many starts inside the window is a crash loop
CRASH_DELAYS_S = (30.0, 120.0, 600.0, 1800.0)
RSS_SAMPLE_S = 60.0
POWER_READ_S = 30.0
ASSERTION_READ_S = 60.0
GROWTH_MB_PER_H = 5.0
GROWTH_RATIO = 1.3
BASELINE_AGE_S = 3600.0
BASELINE_MAX_AGE_S = 5400.0
RSS_HISTORY_S = 7200.0
OVER_BUDGET_GRACE_S = 600.0  # over budget this long without a possible recycle counts as over
RECYCLE_MEMORY_S = 1800.0  # over budget again this soon after a recycle counts as over
SHED_SERVICE = "llm"  # the one service aibrain.core.llm_shed can unload
SHED_STALE_S = 600.0  # flag present this long while the governor is below L3: left behind
SHED_REALERT_S = 21600.0  # a left-behind flag re-alerts every 6 h
FAIL_S_MAX = 900.0
TCP_HOLD_S = 0.5  # a tcp health target must keep the connection open this long
EXEC_TIMEOUT_S = 3.0
KICKSTART_TIMEOUT_S = 10.0

LAUNCHCTL = "/bin/launchctl"

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_LABEL_RE = re.compile(r"^dev\.aibrain\.[a-z0-9_.-]{1,48}$")


class ServicesError(ValueError):
    """The registry file is invalid."""


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HealthSpec:
    kind: str  # "none" | "http" | "tcp" | "unix"
    host: str = ""
    port: int = 0
    path: str = ""


def parse_health(spec: str) -> HealthSpec:
    """Validate a health string. Network probes may only target loopback."""
    if spec == "":
        return HealthSpec("none")
    if spec.startswith("flag:"):
        # healthy while the flag file (relative to the data root) is ABSENT: a service-owned
        # "I am stuck" marker, e.g. the core's flag for an unresponsive helper app
        rel = spec[len("flag:") :]
        p = Path(rel)
        if not rel or p.is_absolute() or ".." in p.parts:
            raise ServicesError(f"flag health path must be relative to the data root: {spec!r}")
        return HealthSpec("flag", path=rel)
    if spec.startswith("unix:"):
        rel = spec[len("unix:") :]
        p = Path(rel)
        if not rel or p.is_absolute() or ".." in p.parts:
            raise ServicesError(f"unix health path must be relative to the data root: {spec!r}")
        return HealthSpec("unix", path=rel)
    parts = urlsplit(spec)
    if parts.scheme not in ("http", "tcp") or parts.hostname not in ("127.0.0.1", "localhost"):
        raise ServicesError(f"health must be http/tcp on 127.0.0.1, unix:<path> or empty: {spec!r}")
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None or not 1 <= port <= 65535:
        raise ServicesError(f"health needs a port: {spec!r}")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return HealthSpec(parts.scheme, parts.hostname, port, path if parts.scheme == "http" else "")


@dataclasses.dataclass(frozen=True)
class ServiceSpec:
    name: str
    label: str
    plist: str
    health: str
    heartbeat: bool
    rss_budget_mb: int
    recycle: str  # "growth" | "never"
    enabled: bool
    grace_s: float
    # > 0: unhealthy only once the health check has also failed for this long in a row
    # (a transient blip never restarts); 0: HEALTH_FAIL_LIMIT failed checks in a row
    fail_s: float = 0.0

    @property
    def health_spec(self) -> HealthSpec:
        return parse_health(self.health)

    @property
    def watched(self) -> bool:
        return self.enabled and (self.heartbeat or self.health != "")


@dataclasses.dataclass(frozen=True)
class Registry:
    services: tuple[ServiceSpec, ...]


_SERVICE_KEYS = frozenset(
    {
        "name",
        "label",
        "plist",
        "health",
        "health_flag",
        "heartbeat",
        "rss_budget_mb",
        "recycle",
        "enabled",
        "grace_s",
        "fail_s",
    }
)


def _service_from(raw: Mapping[str, Any]) -> ServiceSpec:
    unknown = set(raw) - _SERVICE_KEYS
    if unknown:
        raise ServicesError(f"unknown service keys: {sorted(unknown)}")
    name = raw.get("name")
    label = raw.get("label")
    plist = raw.get("plist", "")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ServicesError(f"invalid service name: {name!r}")
    if not isinstance(label, str) or not _LABEL_RE.match(label):
        raise ServicesError(f"{name}: label must look like dev.aibrain.<x>")
    if not isinstance(plist, str) or Path(plist).is_absolute() or ".." in Path(plist).parts:
        raise ServicesError(f"{name}: plist must be a relative path")
    health = raw.get("health", "")
    if not isinstance(health, str):
        raise ServicesError(f"{name}: health must be a string")
    # `health` in services.toml names network or socket targets only (a protected test checks
    # that every network target is loopback). A flag-file check has its own key and becomes
    # "flag:<path>".
    flag = raw.get("health_flag", "")
    if not isinstance(flag, str):
        raise ServicesError(f"{name}: health_flag must be a string")
    if health.startswith("flag:"):
        raise ServicesError(f"{name}: write a flag check as health_flag, not health")
    if flag:
        if health:
            raise ServicesError(f"{name}: health and health_flag are exclusive")
        health = "flag:" + flag
    parse_health(health)
    budget = raw.get("rss_budget_mb")
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 8192:
        raise ServicesError(f"{name}: rss_budget_mb must be an integer 1..8192")
    recycle = raw.get("recycle", "never")
    if recycle not in ("growth", "never"):
        raise ServicesError(f"{name}: recycle must be growth or never")
    heartbeat = raw.get("heartbeat", False)
    enabled = raw.get("enabled", True)
    if not isinstance(heartbeat, bool) or not isinstance(enabled, bool):
        raise ServicesError(f"{name}: heartbeat and enabled must be booleans")
    grace = raw.get("grace_s", 30)
    if isinstance(grace, bool) or not isinstance(grace, (int, float)) or not 0 <= grace <= 600:
        raise ServicesError(f"{name}: grace_s must be 0..600")
    fail_s = raw.get("fail_s", 0)
    if isinstance(fail_s, bool) or not isinstance(fail_s, (int, float)):
        raise ServicesError(f"{name}: fail_s must be a number")
    if not 0 <= fail_s <= FAIL_S_MAX:
        raise ServicesError(f"{name}: fail_s must be 0..{FAIL_S_MAX:.0f}")
    return ServiceSpec(
        name,
        label,
        plist,
        health,
        heartbeat,
        budget,
        recycle,
        enabled,
        float(grace),
        float(fail_s),
    )


def load_registry(path: str | os.PathLike[str]) -> Registry:
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ServicesError(f"services file unreadable: {exc}") from None
    items = raw.get("service")
    if not isinstance(items, list) or not items:
        raise ServicesError("services file has no [[service]] entries")
    tables = cast("list[Any]", items)
    if not all(isinstance(i, dict) for i in tables):
        raise ServicesError("every [[service]] must be a table")
    specs = tuple(_service_from(cast("dict[str, Any]", i)) for i in tables)
    for field in ("name", "label"):
        values = [getattr(s, field) for s in specs]
        if len(set(values)) != len(values):
            raise ServicesError(f"duplicate service {field}")
    return Registry(specs)


def load_services(path: str | os.PathLike[str]) -> tuple[ServiceSpec, ...]:
    return load_registry(path).services


# ---------------------------------------------------------------------------------------------
# heartbeat files
# ---------------------------------------------------------------------------------------------


def write_heartbeat(
    state_dir: Path, name: str, pid: int | None = None, *, now_s: float | None = None
) -> None:
    """Called by a service's loop ONLY when it made progress. mtime = progress, line 1 = pid.
    `now_s` stamps the mtime from the caller's clock (the supervisor compares it with its own
    clock; both are the wall clock live, the same ManualClock in tests)."""
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid service name: {name!r}")
    hb_dir = state_dir / "hb"
    hb_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = hb_dir / f".{name}.tmp"
    tmp.write_text(f"{os.getpid() if pid is None else pid}\n", encoding="ascii")
    if now_s is not None:
        os.utime(tmp, (now_s, now_s))
    os.replace(tmp, hb_dir / name)


def read_heartbeat(path: Path) -> tuple[float, int | None] | None:
    """(mtime in wall seconds, pid or None) or None when the file is missing."""
    try:
        st = path.stat()
        text = path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    first = text.split("\n", 1)[0].strip()
    pid = int(first) if first.isdigit() and 0 < int(first) < 2**31 else None
    return st.st_mtime, pid


# ---------------------------------------------------------------------------------------------
# hooks: everything that touches the machine
# ---------------------------------------------------------------------------------------------

Exec = Callable[[Sequence[str], float], tuple[int, str]]
Notify = Callable[[str, Mapping[str, str]], bool | None]  # False: not queued for the owner


def run_exec(argv: Sequence[str], timeout: float = EXEC_TIMEOUT_S) -> tuple[int, str]:
    """Run a fixed argv (no shell). Returns (exit code, stdout); (-1, '') on a launch failure."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed absolute argv, never shell, never user text
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _log.warning("exec failed (%s): %s", argv[0], exc)
        return -1, ""
    return done.returncode, done.stdout


def probe_tcp_held(host: str, port: int, timeout: float, hold_s: float = TCP_HOLD_S) -> bool:
    """A connect the peer keeps open for hold_s (or answers with bytes). A port forwarder whose
    target is down accepts and then closes at once, which a plain connect counts as healthy; a
    live service holds a new connection open while it waits for the client's first frame."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(hold_s)
            try:
                return s.recv(1) != b""
            except TimeoutError:
                return True
    except OSError:
        return False


def probe_http_status(host: str, port: int, path: str, timeout: float) -> int | None:
    """One unauthenticated GET; no redirect is followed. None when nothing answered."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Connection": "close"})
        return conn.getresponse().status
    except (OSError, http.client.HTTPException):  # fmt: skip
        return None
    finally:
        conn.close()


def probe_health(spec: HealthSpec, data_root: Path, timeout: float = 2.0) -> bool:
    if spec.kind == "none":
        return True
    if spec.kind == "flag":
        return not (data_root / spec.path).exists()
    if spec.kind == "tcp":
        return probe_tcp_held(spec.host, spec.port, timeout)
    if spec.kind == "http":
        return probe_http_status(spec.host, spec.port, spec.path, timeout) == 200
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(data_root / spec.path))
        return True
    except OSError:
        return False


class PsutilProbe:
    """RSS (MB) and CPU (%) per pid; keeps the Process objects so CPU % is meaningful."""

    def __init__(self) -> None:
        self._procs: dict[int, psutil.Process] = {}

    def __call__(self, pid: int) -> tuple[float, float] | None:
        try:
            proc = self._procs.get(pid)
            if proc is None:
                proc = self._procs[pid] = psutil.Process(pid)
            return proc.memory_info().rss / (1024 * 1024), proc.cpu_percent(interval=None)
        except (psutil.Error, OSError):  # fmt: skip
            self._procs.pop(pid, None)
            return None


# The process name of the hosted-model worker CLI the supervisor counts. Set it to yours.
WORKER_PROCESS = "model-worker"


@dataclasses.dataclass(frozen=True)
class WorkerGroup:
    pgid: int
    rss_mb: float
    cpu: float
    procs: int


def worker_groups() -> list[WorkerGroup]:
    """Resident hosted-model worker processes (name WORKER_PROCESS) grouped by process group.
    Read-only: it never kills anything."""
    groups: dict[int, list[float]] = {}
    for proc in psutil.process_iter(["name", "pid"]):
        try:
            if proc.info["name"] != WORKER_PROCESS:
                continue
            pgid = os.getpgid(proc.info["pid"])
            rss = proc.memory_info().rss / (1024 * 1024)
            cpu = proc.cpu_percent(interval=None)
        except (psutil.Error, OSError):  # fmt: skip
            continue
        g = groups.setdefault(pgid, [0.0, 0.0, 0.0])
        g[0] += rss
        g[1] += cpu
        g[2] += 1
    return [WorkerGroup(k, v[0], v[1], int(v[2])) for k, v in sorted(groups.items())]


def _log_notice(key: str, args: Mapping[str, str]) -> None:
    _log.warning("notice %s %s", key, dict(args))


def _never_idle() -> bool:
    return False  # never recycle unless the core says idle and docked


def _usage_green() -> UsageState:
    return UsageState.GREEN


@dataclasses.dataclass
class Hooks:
    exec: Exec = run_exec
    health: Callable[[HealthSpec, Path], bool] = probe_health
    proc: Callable[[int], tuple[float, float] | None] = dataclasses.field(
        default_factory=PsutilProbe
    )
    worker: Callable[[], list[WorkerGroup]] = worker_groups
    notify: Notify = _log_notice
    idle_docked: Callable[[], bool] = _never_idle
    usage: Callable[[], UsageState] = _usage_green


class _CollectBus(Bus):
    """The governor's bus in this process: events are collected, then forwarded by tick()."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(clock)
        self.log: list[tuple[str, Any]] = []

    def publish(self, topic: str, event: Any) -> None:
        self.log.append((topic, event))


# ---------------------------------------------------------------------------------------------
# per-service runtime state
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Svc:
    spec: ServiceSpec
    state: str = "starting"
    reason: str = ""
    grace_until_ns: int = 0
    health_fail: int = 0
    starts: collections.deque[int] = dataclasses.field(
        default_factory=lambda: collections.deque[int]()
    )
    in_loop: bool = False
    loop_idx: int = -1
    next_allowed_ns: int = 0
    healthy_since_ns: int | None = None
    pid: int | None = None
    hb_seen: bool = False
    last_hb_pid: int | None = None
    dead_pid: int | None = None
    rss_mb: float | None = None
    cpu: float | None = None
    hb_age_s: float | None = None
    rss_hist: collections.deque[tuple[int, float]] = dataclasses.field(
        default_factory=lambda: collections.deque[tuple[int, float]]()
    )
    recycled_ns: int | None = None
    over_since_ns: int | None = None
    restarts: int = 0
    shed_seen: bool = False  # the shed flag was present on the last look
    shed_low_since_ns: int | None = None  # flag present while the governor is below L3 since
    shed_alert_ns: int | None = None
    fail_since_ns: int | None = None  # first failed check of the current run of failures


# ---------------------------------------------------------------------------------------------
# the supervisor
# ---------------------------------------------------------------------------------------------


class Supervisor:
    def __init__(
        self,
        services: Sequence[ServiceSpec],
        *,
        clock: Clock,
        state_dir: Path,
        data_root: Path,
        pressure: PressureSource,
        governor: Governor,
        power_reader: SystemPowerReader,
        power: PowerMonitor,
        hooks: Hooks | None = None,
        metrics: Any | None = None,
        sample_s: float = 2.0,
        uid: int | None = None,
        collect_bus: _CollectBus | None = None,
    ) -> None:
        self._clock = clock
        self._state_dir = state_dir
        self._data_root = data_root
        self._pressure = pressure
        self._governor = governor
        self._power_reader = power_reader
        self._power = power
        self._hooks = hooks or Hooks()
        # optional sink with incident(level, svc, msg, data), sample(name, value) and tick();
        # the private metrics store is not part of this repo
        self._metrics = metrics
        self.sample_s = sample_s
        self._uid = os.getuid() if uid is None else uid
        self._bus = collect_bus
        self._svcs = [_Svc(s) for s in services]
        start = clock.monotonic_ns()
        for svc in self._svcs:
            svc.grace_until_ns = start + int(svc.spec.grace_s * _NS)
        self._last_run: dict[str, int] = {}
        self._power_state: PowerState | None = None
        self._caffeinate: bool | None = None
        self._last_sample: PressureSample | None = None
        self._worker: dict[str, Any] = {"resident": False}
        self._snapshot: dict[str, Any] = {}
        self.read_errors = 0
        self.job_errors = 0
        self.kickstarts: list[tuple[str, str]] = []  # (service, reason), newest last

    # public --------------------------------------------------------------------------------

    @property
    def snapshot(self) -> Mapping[str, Any]:
        """The latest snapshot, replaced whole each tick and never mutated."""
        return self._snapshot

    def service(self, name: str) -> _Svc:
        for s in self._svcs:
            if s.spec.name == name:
                return s
        raise KeyError(name)

    def tick(self) -> None:
        now = self._clock.monotonic_ns()
        if self._due("services", SERVICE_INTERVAL_S, now):
            self._job(self._check_services, now)
        self._job(self._sample_governor, now)
        if self._due("power", POWER_READ_S, now):
            self._job(self._read_power, now)
        if self._due("assertion", ASSERTION_READ_S, now):
            self._job(self._read_assertion, now)
        if self._due("minute", RSS_SAMPLE_S, now):
            self._job(self._minute_jobs, now)
        self._job(self._publish_snapshot, now)

    async def run(self) -> None:
        """Tick forever, each tick on a worker thread; cancel the task to stop."""
        while True:
            await asyncio.to_thread(self.tick)
            await self._clock.sleep(self.sample_s)

    # scheduling ----------------------------------------------------------------------------

    def _due(self, name: str, every_s: float, now: int) -> bool:
        last = self._last_run.get(name)
        if last is not None and now - last < int(every_s * _NS):
            return False
        self._last_run[name] = now
        return True

    def _job(self, fn: Callable[[int], None], now: int) -> None:
        try:
            fn(now)
        except Exception:  # one failing job must not stop the others or the supervisor
            self.job_errors += 1
            _log.exception("supervisor job %s failed", getattr(fn, "__name__", "?"))

    def _incident(
        self, level: str, svc: str, msg: str, data: Mapping[str, Any] | None = None
    ) -> None:
        if self._metrics is None:
            return
        try:
            self._metrics.incident(level, svc, msg, data)
        except Exception:
            _log.exception("could not record incident")

    def _wall_s(self) -> float:
        return self._clock.time_ns() / _NS

    # services ------------------------------------------------------------------------------

    def _check_services(self, now: int) -> None:
        for svc in self._svcs:
            spec = svc.spec
            if not spec.enabled:
                svc.state = "disabled"
                continue
            if self._shed_stop(svc, now):
                continue
            self._refresh_proc(svc, now)
            if not spec.watched:
                svc.state = "unwatched"
                continue
            stale = False
            if spec.heartbeat:
                hb = read_heartbeat(self._state_dir / "hb" / spec.name)
                if hb is None:
                    svc.hb_age_s = None
                    stale = True
                else:
                    svc.hb_age_s = max(0.0, self._wall_s() - hb[0])
                    stale = svc.hb_age_s > STALE_INTERVALS * SERVICE_INTERVAL_S
            unhealthy = False
            if spec.health:
                if self._hooks.health(spec.health_spec, self._data_root):
                    svc.health_fail = 0
                else:
                    svc.health_fail += 1
                    if svc.health_fail == 1:  # every reset of the count starts a new run
                        svc.fail_since_ns = now
                unhealthy = svc.health_fail >= HEALTH_FAIL_LIMIT and self._failed_long(svc, now)
            if not (stale or unhealthy):
                svc.state = "ok"
                svc.reason = ""
                self._track_recovery(svc, now)
                continue
            svc.healthy_since_ns = None
            svc.reason = "heartbeat_stale" if stale else "health_failed"
            if now < svc.grace_until_ns:
                svc.state = "starting"
                continue
            svc.state = "stale" if stale else "unhealthy"
            self._restart(svc, now, svc.reason)

    def _shed_stop(self, svc: _Svc, now: int) -> bool:
        """True while the governor's shed flag marks this service as stopped on purpose: nothing
        is counted, kicked or alerted. When the flag goes the service gets a fresh start grace
        (restore() kickstarts it and the model needs its page-in). A flag still there after the
        governor left L3 (the supervisor restarted during a shed: the governor forgets its shed
        list, so nobody removes it) is alerted once and every SHED_REALERT_S, still without a
        kick, because the launcher would refuse to start and loop."""
        if svc.spec.name != SHED_SERVICE or not is_shed(self._state_dir):
            if svc.shed_seen:
                svc.shed_seen = False
                svc.health_fail = 0
                svc.healthy_since_ns = None
                svc.grace_until_ns = max(svc.grace_until_ns, now + int(svc.spec.grace_s * _NS))
            svc.shed_low_since_ns = None
            svc.shed_alert_ns = None
            return False
        svc.shed_seen = True
        svc.health_fail = 0
        svc.healthy_since_ns = None
        svc.over_since_ns = None
        svc.pid, svc.rss_mb, svc.cpu, svc.hb_age_s = None, None, None, None
        svc.state, svc.reason = "shed", "llm_shed"
        # below L3 the governor may still hold the shed (its restore hold): not stale
        if self._governor.level >= Level.L3 or SHED_SERVICE in self._governor.shed_names:
            svc.shed_low_since_ns = None
            svc.shed_alert_ns = None
            return True
        if svc.shed_low_since_ns is None:
            svc.shed_low_since_ns = now
        if now - svc.shed_low_since_ns >= int(SHED_STALE_S * _NS):
            svc.state, svc.reason = "shed_stale", "llm_shed_stale"
            if svc.shed_alert_ns is None or now - svc.shed_alert_ns >= int(SHED_REALERT_S * _NS):
                svc.shed_alert_ns = now
                self._incident("warning", "supervisor", f"{svc.spec.name} shed flag left behind")
                self._hooks.notify(
                    "supervisor.llm_shed_stale",
                    {"service": svc.spec.name, "level": self._governor.level.name},
                )
        return True

    def _refresh_proc(self, svc: _Svc, now: int) -> None:
        hb = read_heartbeat(self._state_dir / "hb" / svc.spec.name) if svc.spec.heartbeat else None
        pid = hb[1] if hb else None
        info = self._hooks.proc(pid) if pid else None  # read once per tick (CPU is a delta)
        if svc.spec.heartbeat:
            # A restart the supervisor did not start (the owner's kickstart, a launchd respawn)
            # gets the same start grace as one it did: a vanished heartbeat of a gone process, or
            # a new heartbeat pid, begins the grace from now (without it one outside restart set
            # off a restart storm).
            if hb is None:
                if svc.hb_seen and (
                    svc.last_hb_pid is None or self._hooks.proc(svc.last_hb_pid) is None
                ):
                    self._external_restart(svc, now)
                svc.hb_seen = False
            else:
                svc.hb_seen = True
                if pid is not None:
                    if svc.last_hb_pid is not None and pid != svc.last_hb_pid:
                        # a new pid after a dead pid already counted and graced (ours or an
                        # outside restart) is the same restart: no second count, no extension
                        if svc.dead_pid != svc.last_hb_pid:
                            self._external_restart(svc, now)
                    elif pid != svc.dead_pid and info is None:
                        # the real shape: the file stays with the DEAD pid until the new core
                        # writes; the process is gone, someone else is restarting it
                        svc.dead_pid = pid
                        self._external_restart(svc, now)
                    svc.last_hb_pid = pid
        if pid != svc.pid:
            svc.pid = pid
            svc.rss_hist.clear()
        svc.rss_mb, svc.cpu = info if info else (None, None)
        if svc.rss_mb is not None and svc.rss_mb > svc.spec.rss_budget_mb:
            if svc.over_since_ns is None:
                svc.over_since_ns = now
        else:
            svc.over_since_ns = None

    @staticmethod
    def _external_restart(svc: _Svc, now: int, *, count: bool = True) -> None:
        """A restart the supervisor did not start: grace from now, counted in the crash-loop
        window; past the limit (or in a loop) no grace, so the normal restart path runs and the
        crash_loop notification fires."""
        if count:
            horizon = now - int(CRASH_WINDOW_S * _NS)
            while svc.starts and svc.starts[0] < horizon:
                svc.starts.popleft()
            svc.starts.append(now)
        if svc.in_loop or len(svc.starts) > CRASH_LIMIT:
            return
        svc.grace_until_ns = max(svc.grace_until_ns, now + int(svc.spec.grace_s * _NS))

    def _track_recovery(self, svc: _Svc, now: int) -> None:
        if svc.healthy_since_ns is None:
            svc.healthy_since_ns = now
        if svc.in_loop and now - svc.healthy_since_ns >= int(CRASH_WINDOW_S * _NS):
            svc.in_loop = False
            svc.loop_idx = -1
            svc.next_allowed_ns = 0
            svc.starts.clear()
            self._incident("info", "supervisor", "crash loop cleared", {"service": svc.spec.name})

    def _failed_long(self, svc: _Svc, now: int) -> bool:
        """With fail_s set, the failures must also span fail_s (a blip never restarts)."""
        if svc.spec.fail_s <= 0:
            return True
        since = svc.fail_since_ns
        return since is not None and now - since >= int(svc.spec.fail_s * _NS)

    def _restart(self, svc: _Svc, now: int, reason: str) -> bool:
        """Restart a service, honouring the crash-loop delays. True when a kickstart was sent."""
        if now < svc.next_allowed_ns:
            svc.state = "crash_loop"
            return False
        return self._kick(svc, now, reason)

    def _kick(self, svc: _Svc, now: int, reason: str) -> bool:
        """launchctl kickstart -k, counted as a new start in the crash-loop window."""
        target = f"gui/{self._uid}/{svc.spec.label}"
        code, _ = self._hooks.exec((LAUNCHCTL, "kickstart", "-k", target), KICKSTART_TIMEOUT_S)
        # A kickstart that timed out or failed is "restart in progress" (launchd may still be
        # queueing it): the grace runs from when the call RETURNED, not from the tick's start.
        now = max(now, self._clock.monotonic_ns())
        self.kickstarts.append((svc.spec.name, reason))
        data: dict[str, Any] = {"exit": code}
        _log.warning("restart %s (%s) exit=%s", svc.spec.name, reason, code)
        self._incident("warning", "supervisor", f"restart {svc.spec.name}: {reason}", data)
        self._count_start(svc, now, reason)
        svc.grace_until_ns = now + int(svc.spec.grace_s * _NS)
        svc.health_fail = 0
        svc.healthy_since_ns = None
        return True

    def _count_start(self, svc: _Svc, now: int, reason: str) -> None:
        """One restart in the crash-loop window; past CRASH_LIMIT the delays and ONE notice."""
        horizon = now - int(CRASH_WINDOW_S * _NS)
        while svc.starts and svc.starts[0] < horizon:
            svc.starts.popleft()
        svc.starts.append(now)
        svc.restarts += 1
        svc.dead_pid = svc.last_hb_pid  # the pid we just killed is already counted
        if svc.in_loop or len(svc.starts) > CRASH_LIMIT:
            if not svc.in_loop:
                svc.in_loop = True
                svc.loop_idx = 0
                self._hooks.notify(
                    "supervisor.crash_loop",
                    {"service": svc.spec.name, "starts": str(len(svc.starts)), "reason": reason},
                )
            else:
                svc.loop_idx = min(svc.loop_idx + 1, len(CRASH_DELAYS_S) - 1)
            svc.next_allowed_ns = now + int(CRASH_DELAYS_S[svc.loop_idx] * _NS)

    # RSS recycling ---------------------------------------------------------------------------

    def _minute_jobs(self, now: int) -> None:
        for svc in self._svcs:
            if svc.rss_mb is None:
                continue
            svc.rss_hist.append((now, svc.rss_mb))
            while svc.rss_hist and svc.rss_hist[0][0] < now - int(RSS_HISTORY_S * _NS):
                svc.rss_hist.popleft()
            self._maybe_recycle(svc, now)
        self._worker = self._read_worker()
        self._record_metrics()
        if self._metrics is not None:
            self._metrics.tick()

    def growth_exceeded(self, svc: _Svc, now: int) -> bool:
        """Slope > 5 MB/h and RSS > 1.3x the baseline from about an hour ago."""
        if svc.rss_mb is None:
            return False
        base: tuple[int, float] | None = None
        for t, mb in svc.rss_hist:
            age = (now - t) / _NS
            if BASELINE_AGE_S <= age <= BASELINE_MAX_AGE_S:
                base = (t, mb)  # keeps the newest sample that is at least an hour old
        if base is None:
            return False
        hours = (now - base[0]) / _NS / 3600.0
        slope = (svc.rss_mb - base[1]) / hours
        return slope > GROWTH_MB_PER_H and svc.rss_mb > GROWTH_RATIO * base[1]

    def _maybe_recycle(self, svc: _Svc, now: int) -> None:
        if svc.spec.recycle != "growth" or svc.state != "ok" or svc.rss_mb is None:
            return
        if svc.recycled_ns is not None and now - svc.recycled_ns < int(RECYCLE_MEMORY_S * _NS):
            return  # one recycle per half hour: a service still over budget is the governor's
        grew = self.growth_exceeded(svc, now)
        over = svc.rss_mb > svc.spec.rss_budget_mb
        if not (grew or over) or not self._hooks.idle_docked():
            return
        if self._restart(svc, now, "rss_growth" if grew else "rss_over_budget"):
            svc.recycled_ns = now
            svc.rss_hist.clear()

    def rss_over_budget(self, now: int) -> bool:
        """For the governor: over budget even after a recycle, or cannot be recycled."""
        for svc in self._svcs:
            if svc.over_since_ns is None or not svc.spec.enabled:
                continue
            recycled = svc.recycled_ns is not None and now - svc.recycled_ns < int(
                RECYCLE_MEMORY_S * _NS
            )
            if recycled or now - svc.over_since_ns >= int(OVER_BUDGET_GRACE_S * _NS):
                return True
        return False

    # governor --------------------------------------------------------------------------------

    def _sample_governor(self, now: int) -> None:
        try:
            raw = self._pressure.read()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.read_errors += 1
            _log.warning("pressure input unreadable, governor skipped this tick: %s", exc)
            return
        sample = dataclasses.replace(
            raw,
            on_battery_s=self._power.on_battery_s,
            rss_over_budget=self.rss_over_budget(now),
            usage=self._hooks.usage(),
        )
        self._last_sample = sample
        self._governor.observe(sample)
        self._forward_events()
        try:
            self._governor.write_state(self._state_dir / "governor.json")
        except OSError as exc:
            _log.warning("could not write governor.json: %s", exc)

    def _forward_events(self) -> None:
        if self._bus is None:
            return
        events, self._bus.log = self._bus.log, []
        for topic, ev in events:
            if isinstance(ev, Announce):
                self._hooks.notify(ev.text_key, ev.args)
            elif isinstance(ev, GovernorLevelChanged | ThermalChanged):
                self._incident("info", "governor", f"{topic} {ev.level}")

    # power -----------------------------------------------------------------------------------

    def _read_power(self, now: int) -> None:
        del now
        try:
            self._power_state = self._power_reader.read_state()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            _log.warning("battery state unreadable: %s", exc)
            return
        self._power.update(self._power_state)
        if self._power.take_notice():  # once per battery episode, after 10 minutes
            minutes = str(int(self._power.on_battery_s // 60))
            self._hooks.notify("power.on_battery", {"minutes": minutes})

    def _read_assertion(self, now: int) -> None:
        del now
        try:
            present = self._power_reader.caffeinate_ok()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            _log.warning("assertions unreadable: %s", exc)
            self._caffeinate = None
            return
        if self._caffeinate is not False and not present:
            self._incident("warning", "supervisor", "keep-awake assertion missing")
        self._caffeinate = present

    # hosted-model worker -------------------------------------------------------------------

    def _read_worker(self) -> dict[str, Any]:
        groups = self._hooks.worker()
        if not groups:
            return {"resident": False}
        purpose = ""
        with contextlib.suppress(OSError, ValueError, IndexError):
            text = (self._state_dir / "worker_purpose").read_text(
                encoding="utf-8", errors="replace"
            )
            purpose = text.strip().splitlines()[0][:64] if text.strip() else ""
        return {
            "resident": True,
            "groups": len(groups),
            "rss_mb": sum(g.rss_mb for g in groups),
            "cpu": sum(g.cpu for g in groups),
            "purpose": purpose,
        }

    # metrics ---------------------------------------------------------------------------------

    def _record_metrics(self) -> None:
        m = self._metrics
        if m is None:
            return
        for svc in self._svcs:
            if svc.rss_mb is not None:
                m.sample(f"svc.{svc.spec.name}.rss_mb", svc.rss_mb)
            if svc.cpu is not None:
                m.sample(f"svc.{svc.spec.name}.cpu", svc.cpu)
        s = self._last_sample
        if s is not None:
            m.sample("mac.compressor_mb", s.compressor_mb)
            m.sample("mac.swap_used_mb", s.swap_used_mb)
            m.sample("mac.pressure_level", s.pressure_level)
        m.sample("governor.level", int(self._governor.level))
        if self._power_state is not None and self._power_state.battery_pct is not None:
            m.sample("mac.battery_pct", self._power_state.battery_pct)
        m.sample("worker_rss_mb", float(self._worker.get("rss_mb", 0.0)))
        m.sample("worker_cpu", float(self._worker.get("cpu", 0.0)))

    # snapshot --------------------------------------------------------------------------------

    def _publish_snapshot(self, now: int) -> None:
        info = self._hooks.proc(os.getpid())
        mac: dict[str, Any] = {
            "caffeinate": self._caffeinate,
            "on_battery": bool(self._power_state and self._power_state.on_battery),
            "on_battery_s": self._power.on_battery_s,
            "battery_pct": self._power_state.battery_pct if self._power_state else None,
            "charge_state": self._power_state.charge_state if self._power_state else "",
        }
        if self._last_sample is not None:
            mac.update(
                pressure_level=self._last_sample.pressure_level,
                compressor_mb=self._last_sample.compressor_mb,
                swap_used_mb=self._last_sample.swap_used_mb,
                thermal=self._last_sample.thermal.name,
            )
        services: list[dict[str, Any]] = []
        for svc in self._svcs:
            wait = max(0.0, (svc.next_allowed_ns - now) / _NS)
            services.append(
                {
                    "name": svc.spec.name,
                    "label": svc.spec.label,
                    "state": "crash_loop" if svc.in_loop and wait > 0 else svc.state,
                    "reason": svc.reason,
                    "pid": svc.pid,
                    "rss_mb": svc.rss_mb,
                    "cpu": svc.cpu,
                    "budget_mb": svc.spec.rss_budget_mb,
                    "hb_age_s": svc.hb_age_s,
                    "restarts": svc.restarts,
                    "next_retry_s": wait,
                }
            )
        self._snapshot = {
            "ts": self._wall_s(),
            "services": services,
            "governor": self._governor.snapshot(),
            "mac": mac,
            "worker": dict(self._worker),
            "supervisor": {
                "rss_mb": info[0] if info else None,
                "job_errors": self.job_errors,
                "read_errors": self.read_errors,
            },
        }


# ---------------------------------------------------------------------------------------------
# process entry (dev.aibrain.watch)
# ---------------------------------------------------------------------------------------------


def build_supervisor(
    registry: Registry,
    *,
    clock: Clock,
    state_dir: Path,
    data_root: Path,
    pressure: PressureSource,
    governor_cfg: object | None = None,
    hooks: Hooks | None = None,
    metrics: Any | None = None,
    sample_s: float = 2.0,
    uid: int | None = None,
    power_reader: SystemPowerReader | None = None,
) -> Supervisor:
    """Wire the governor (collecting bus, ShedBook at state/shedders.json) into a Supervisor."""
    bus = _CollectBus(clock)
    book = ShedBook(state_dir / "shedders.json")
    book.load()
    policy = GovernorPolicy.from_config(governor_cfg) if governor_cfg is not None else None
    governor = Governor(clock, policy, bus=bus, book=book)
    hooks = hooks or Hooks()
    llm = next((s for s in registry.services if s.name == SHED_SERVICE and s.enabled), None)
    if llm is not None:
        # the L3 shedder must be registered here, or L3 never frees llama-server. launchctl
        # goes through the hooks (tests fake it); a flag already there is adopted and restored
        # by the governor (no hand removal after a restart)
        register_llm_shedder(
            governor,
            state_dir,
            uid=uid,
            label=llm.label,
            runner=hooks.exec,
            wall=lambda: clock.time_ns() / _NS,
        )
    return Supervisor(
        registry.services,
        clock=clock,
        state_dir=state_dir,
        data_root=data_root,
        pressure=pressure,
        governor=governor,
        power_reader=power_reader or SystemPowerReader(),
        power=PowerMonitor(clock),
        hooks=hooks,
        metrics=metrics,
        sample_s=sample_s,
        uid=uid,
        collect_bus=bus,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the supervisor until SIGTERM/SIGINT. Written for this repo: a minimal entry point.
    Notices go to the log (the private version queues them for the owner and also serves the
    status page)."""
    import argparse

    from aibrain.core.clock import SystemClock
    from aibrain.core.config import (
        ConfigError,
        Paths,
        default_config,
        load_config,
        load_deployed_config,
    )
    from aibrain.core.pressure import SystemPressureSource

    parser = argparse.ArgumentParser(prog="aibrain-supervisor")
    parser.add_argument("--services", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = Paths.resolve()
    registry = load_registry(args.services)
    try:  # --config: an explicit file; else <data root>/config/config.toml
        cfg = load_config(args.config) if args.config else load_deployed_config(paths)
    except ConfigError as exc:
        _log.error("config invalid, supervising with defaults: %s", exc)
        cfg = default_config(paths)
    sup = build_supervisor(
        registry,
        clock=SystemClock(),
        state_dir=paths.state,
        data_root=paths.root,
        pressure=SystemPressureSource(),
        governor_cfg=cfg.governor,
        sample_s=cfg.governor.sample_s,
    )

    async def _serve() -> None:
        loop = asyncio.get_running_loop()
        task = spawn("supervisor-run", sup.run())
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, task.cancel)
        with contextlib.suppress(asyncio.CancelledError):
            await task

    asyncio.run(_serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
