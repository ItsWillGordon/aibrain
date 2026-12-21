"""The supervisor registers the L3 llama-server shedder, and the restore hold stops a flap.

The bug this covers, as seen live on the 8 GB machine: governor L3 ['swap_growth',
'swapout_rate', 'free_l1'], capabilities.llama_loaded False, shed [] and llama-server still
running, because nothing called register_llm_shedder. A shed by hand (state/llm-shed written,
llama stopped) dropped swap from 1.25 to 0.67 GB. These tests drive build_supervisor() with a
fake launchctl (the Hooks exec) and a ManualClock, and replay that incident as a closed loop:
the shed frees about 3.3 GB and swap drops to 0.67 GB, the reload takes it back.
"""

from __future__ import annotations

import itertools
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from aibrain.core.clock import ManualClock
from aibrain.core.governor import Governor, Level
from aibrain.core.llm_shed import (
    LAUNCHCTL,
    MAX_SHED_S,
    MIN_SHED_S,
    SHED_FLAG,
    LlamaShedder,
    flag_age_s,
    is_shed,
    register_llm_shedder,
)
from aibrain.core.power import SystemPowerReader
from aibrain.core.pressure import (
    PressureSample,
    ScriptedPressureSource,
    Thermal,
    UsageState,
)
from aibrain.core.supervisor import (
    SHED_STALE_S,
    Hooks,
    Registry,
    ServiceSpec,
    Supervisor,
    build_supervisor,
)

START_NS = 1_000_000_000_000
UID = 501
TARGET = f"gui/{UID}/dev.aibrain.localmodel"
TERM = (LAUNCHCTL, "kill", "SIGTERM", TARGET)
RESTORE = (LAUNCHCTL, "kickstart", TARGET)
HEALTHY = Path(__file__).resolve().parent / "fixtures"
BATT_AC = (HEALTHY / "pmset_g_batt.txt").read_text()  # recorded
NOT_RUNNING = "gui/501/dev.aibrain.localmodel = {\n\tstate = not running\n}\n"  # constructed
ASSERT_OK = "Assertion status system-wide:\n   PreventUserIdleSystemSleep     1\n"  # constructed


def _pmset(argv: Sequence[str]) -> str:
    return BATT_AC if "batt" in argv else ASSERT_OK


def llm_spec(enabled: bool = True) -> ServiceSpec:
    """The llm row of config/services.example.toml (health and grace as there)."""
    return ServiceSpec(
        name="llm",
        label="dev.aibrain.localmodel",
        plist="ops/launchd/dev.aibrain.localmodel.plist",
        health="http://127.0.0.1:47149/health",
        heartbeat=False,
        rss_budget_mb=2300,
        recycle="never",
        enabled=enabled,
        grace_s=120.0,
    )


class Rig:
    """build_supervisor() with every machine touch faked; launchctl is a recording fake."""

    def __init__(
        self,
        tmp: Path,
        *,
        services: Sequence[ServiceSpec] | None = None,
        kill_code: int = 0,
        flag_age: float | None = None,
    ) -> None:
        self.clock = ManualClock(START_NS)
        self.state = tmp / "state"
        self.state.mkdir()
        (tmp / "data").mkdir()
        if flag_age is not None:  # a shed made before the supervisor started
            (self.state / SHED_FLAG).write_text("shed by hand\n", encoding="utf-8")
            t = self.clock.time_ns() / 1e9 - flag_age
            os.utime(self.state / SHED_FLAG, (t, t))
        self.execs: list[tuple[str, ...]] = []
        self.kill_code = kill_code
        self.notices: list[tuple[str, dict[str, str]]] = []
        self.pressure = ScriptedPressureSource([PressureSample()])
        hooks = Hooks(
            exec=self._exec,
            health=lambda spec, root: False,  # a shed llama-server never answers
            proc=lambda pid: None,
            worker=list,
            notify=lambda key, args: self.notices.append((key, dict(args))),
            idle_docked=lambda: False,
            usage=lambda: UsageState.GREEN,
        )
        self.sup: Supervisor = build_supervisor(
            Registry(tuple(services if services is not None else [llm_spec()])),
            clock=self.clock,
            state_dir=self.state,
            data_root=tmp / "data",
            pressure=self.pressure,
            hooks=hooks,
            sample_s=5.0,
            uid=UID,
            power_reader=SystemPowerReader(runner=_pmset),
        )

    def _exec(self, argv: Sequence[str], timeout: float) -> tuple[int, str]:
        self.execs.append(tuple(argv))
        if tuple(argv[:2]) == (LAUNCHCTL, "kill"):
            return self.kill_code, "" if self.kill_code == 0 else "Could not find service"
        if tuple(argv[:2]) == (LAUNCHCTL, "print"):
            return 0, NOT_RUNNING
        return 0, ""

    @property
    def gov(self) -> Governor:
        return self.sup._governor  # pyright: ignore[reportPrivateUsage]

    def run(self, seconds: float, sample: PressureSample | None = None) -> None:
        if sample is not None:
            self.pressure.set(sample)
        for _ in range(round(seconds / 5.0)):
            self.clock.advance(5.0)
            self.sup.tick()

    def calls(self, verb: str) -> list[tuple[str, ...]]:
        return [e for e in self.execs if len(e) > 1 and e[0] == LAUNCHCTL and e[1] == verb]

    def health_kicks(self) -> list[tuple[str, ...]]:
        return [e for e in self.calls("kickstart") if "-k" in e]

    @property
    def flag(self) -> bool:
        return is_shed(self.state)


L3 = PressureSample(pressure_level=4)
CALM = PressureSample()


class _Grab(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"{record.levelname} {record.getMessage()}")


# wiring ----------------------------------------------------------------------------------------


def test_build_supervisor_registers_the_llm_shedder(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    names = [s.name for s in rig.gov.ranked_shedders()]
    assert names == ["llm"]
    s = rig.gov.ranked_shedders()[0]
    assert isinstance(s, LlamaShedder) and s.min_level == 3


def test_no_shedder_without_an_enabled_llm_service(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert Rig(tmp_path / "a", services=[]).gov.ranked_shedders() == []
    assert Rig(tmp_path / "b", services=[llm_spec(enabled=False)]).gov.ranked_shedders() == []


# shed and restore through the supervisor tick -------------------------------------------------


def test_l3_writes_the_flag_and_terms_the_llm_label(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(90, L3)
    assert rig.gov.level is Level.L3 and rig.flag
    assert rig.calls("kill") == [TERM]
    assert (rig.state / SHED_FLAG).read_text(encoding="utf-8") == "governor L3\n"
    assert rig.gov.shed_names == ("llm",)
    assert rig.sup.service("llm").state == "shed"


def test_l2_restores_only_after_the_minimum_shed_time(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(90, L3)
    rig.run(130, CALM)
    assert rig.gov.level is Level.L2
    assert rig.flag and rig.calls("kickstart") == [], "no restore the moment L3 clears"
    rig.run(MIN_SHED_S - 30)
    assert rig.flag and rig.calls("kickstart") == []
    rig.run(40)
    assert not rig.flag and rig.calls("kickstart") == [RESTORE]
    assert rig.gov.shed_names == ()
    assert rig.health_kicks() == []


def test_no_shed_at_l1_or_l2(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(90, PressureSample(free_mb=1000.0))
    assert rig.gov.level is Level.L1
    rig.run(90, PressureSample(thermal=Thermal.SERIOUS))
    assert rig.gov.level is Level.L2
    rig.run(600)
    assert not rig.flag and rig.calls("kill") == [] and rig.gov.shed_names == ()


def test_a_failed_term_is_logged_and_the_tick_goes_on(tmp_path: Path) -> None:
    grab = _Grab()
    log = logging.getLogger("aibrain.core.llm_shed")
    log.addHandler(grab)
    try:
        rig = Rig(tmp_path, kill_code=113)
        rig.run(90, L3)
        rig.run(60)
    finally:
        log.removeHandler(grab)
    assert rig.gov.level is Level.L3 and rig.flag and rig.calls("kill") == [TERM]
    assert any(line.startswith("WARNING llm shed: launchctl kill") for line in grab.lines)
    assert rig.sup.job_errors == {} or "governor" not in str(rig.sup.job_errors)


def test_a_shedder_that_raises_never_crashes_the_governor(tmp_path: Path) -> None:
    def broken(argv: Sequence[str], timeout: float) -> tuple[int, str]:
        raise OSError("launchctl went away")

    clock = ManualClock(START_NS)
    gov = Governor(clock)
    register_llm_shedder(gov, tmp_path / "state", uid=UID, runner=broken)
    grab = _Grab()
    log = logging.getLogger("aibrain.core.governor")
    log.addHandler(grab)
    try:
        for _ in range(45):
            clock.advance(2.0)
            gov.observe(L3)
    finally:
        log.removeHandler(grab)
    assert gov.level is Level.L3
    assert any("shedder llm failed to shed" in line for line in grab.lines)


def test_the_health_restart_is_skipped_while_shed_and_during_the_hold(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.run(90, L3)
    rig.run(1200)  # health fails every probe: a running watchdog would kick within 135 s
    assert rig.health_kicks() == [] and rig.sup.service("llm").restarts == 0
    rig.run(130 + MIN_SHED_S - 30, CALM)  # down at L2, still held
    assert rig.flag and rig.health_kicks() == []
    assert [n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"] == []


# a flag already there at start-up (a shed made by hand before the supervisor started) ---------


def test_an_existing_flag_is_adopted_and_restored_at_the_normal_time(tmp_path: Path) -> None:
    rig = Rig(tmp_path, flag_age=1200.0)
    assert rig.gov.shed_names == ("llm",) and rig.flag
    warm = rig.gov.policy.swap_min_span_s + rig.gov.policy.up_after_s
    rig.run(warm - 20, CALM)
    assert rig.flag and rig.calls("kickstart") == [], "waits until every L3 signal is watched"
    assert rig.sup.service("llm").state == "shed"
    rig.run(30)
    assert not rig.flag and rig.calls("kickstart") == [RESTORE] and rig.calls("kill") == []
    assert rig.gov.shed_names == ()
    assert [n for n in rig.notices if n[0] == "supervisor.llm_shed_stale"] == []
    assert warm > SHED_STALE_S  # so the stale rule really was tested against the hold


def test_an_adopted_flag_stays_while_l3_holds_then_restores_after_the_hold(tmp_path: Path) -> None:
    rig = Rig(tmp_path, flag_age=60.0)
    rig.run(1500, L3)
    assert rig.gov.level is Level.L3 and rig.flag
    assert rig.calls("kill") == [], "already shed: no second TERM"
    rig.run(130 + MIN_SHED_S + 10, CALM)
    assert not rig.flag and rig.calls("kickstart") == [RESTORE]


def test_flag_age_comes_from_the_mtime(tmp_path: Path) -> None:
    assert flag_age_s(tmp_path, lambda: 5000.0) is None
    (tmp_path / SHED_FLAG).write_text("x\n", encoding="utf-8")
    os.utime(tmp_path / SHED_FLAG, (4000.0, 4000.0))
    assert flag_age_s(tmp_path, lambda: 5000.0) == 1000.0
    assert flag_age_s(tmp_path, lambda: 1000.0) == 0.0  # a future mtime is age 0


# the incident's trace, closed loop: does L3 -> shed -> L2 -> restore flap? -----------------------

TICK = 2.0
FREE_LOADED = (
    850.0  # settled available MB with the local model loaded
)
FREED_MB = 3300.0  # what the shed frees
SWAP_BASE = 700.0  # swap before the runaway (under 1.25 GB - 500 MB, as swap_growth fired)
SWAP_TOP = 1280.0  # 1.25 GB when L3 was reached
SWAP_SHED = 686.0  # 0.67 GB after the shed by hand
RUNAWAY_MB_PER_H = 870.0
RELOAD_S = 120.0
# the incident listed swapout_rate (over 1000 pages/min); the rate itself was not recorded
SWAPOUTS_PER_TICK = 50  # 1500 pages/min during the runaway


class World:
    """The machine as a closed loop: llama loaded or not, swap and free memory follow it."""

    def __init__(self, *, load_stays: bool) -> None:
        self.loaded = True
        self.load_stays = load_stays  # the load that grew swap is still there after a restore
        self.t = 0.0
        self.swap = SWAP_BASE
        self.swapouts = 100_000
        self.reload_at: float | None = None
        self.sheds: list[float] = []
        self.restores: list[float] = []
        self.runaway_from = 3700.0  # an hour of flat swap first: the window's baseline

    def launchctl(self, argv: Sequence[str], timeout: float) -> tuple[int, str]:
        if argv[1] == "kill":
            self.loaded = False
            self.sheds.append(self.t)
            self.swap = SWAP_SHED
        elif argv[1] == "kickstart":
            self.loaded = True
            self.restores.append(self.t)
            self.reload_at = self.t
        return 0, ""

    def step(self) -> PressureSample:
        self.t += TICK
        free = FREE_LOADED + FREED_MB
        if self.loaded:
            reload = 1.0
            if self.reload_at is not None:
                reload = min(1.0, (self.t - self.reload_at) / RELOAD_S)
            free = FREE_LOADED + FREED_MB * (1.0 - reload)
            if self.reload_at is not None and self.load_stays:
                target = SWAP_SHED + (SWAP_TOP - SWAP_SHED) * reload
                if target > self.swap:
                    self.swapouts += int((target - self.swap) * 64)  # 16 KB pages
                    self.swap = target
            elif self.reload_at is None and self.t >= self.runaway_from and self.swap < SWAP_TOP:
                grow = RUNAWAY_MB_PER_H * TICK / 3600.0
                self.swap = min(SWAP_TOP, self.swap + grow)
                self.swapouts += SWAPOUTS_PER_TICK
        return PressureSample(
            pressure_level=2,
            compressor_mb=1660.0,
            swap_used_mb=self.swap,
            pageouts=12674,
            swapouts=self.swapouts,
            free_mb=free,
            uptime_s=6000.0 + self.t,
        )


class _NoHold(LlamaShedder):
    """The control: the shedder without a restore hold, restored the moment L3 clears."""

    min_shed_s = 0.0
    max_shed_s = 0.0


def incident(
    state: Path, *, load_stays: bool, hold: bool, hours: float = 4.0
) -> tuple[World, Governor]:
    world = World(load_stays=load_stays)
    clock = ManualClock(START_NS)
    gov = Governor(clock)
    if hold:
        register_llm_shedder(gov, state, uid=UID, runner=world.launchctl)
    else:
        gov.register(_NoHold(state, uid=UID, runner=world.launchctl))
    for _ in range(round(hours * 3600.0 / TICK)):
        clock.advance(TICK)
        gov.observe(world.step())
    return world, gov


def _first_l3(gov: Governor) -> int:
    return next(i for i, t in enumerate(gov.transitions) if t.new is Level.L3)


def test_the_incident_reaches_l3_for_the_reasons_seen_live(tmp_path: Path) -> None:
    world, gov = incident(tmp_path, load_stays=True, hold=True, hours=1.75)
    first = gov.transitions[_first_l3(gov)]
    assert {"swap_growth", "swapout_rate", "free_l1"} <= set(first.reasons)
    assert first.shed == ("llm",) and len(world.sheds) == 1


def test_without_a_hold_the_incident_flaps(tmp_path: Path) -> None:
    world, _ = incident(tmp_path, load_stays=True, hold=False)
    gaps = [b - a for a, b in itertools.pairwise(world.sheds)]
    median = sorted(gaps)[len(gaps) // 2]
    assert len(world.sheds) >= 15 and median < 300.0, f"control: {len(world.sheds)}: {gaps}"


def test_with_the_hold_the_incident_does_not_flap(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    held, _ = incident(tmp_path / "a", load_stays=True, hold=True, hours=6.0)
    bare, _ = incident(tmp_path / "b", load_stays=True, hold=False, hours=6.0)
    assert held.sheds[0] == bare.sheds[0], "L3 and the first shed are not delayed"
    gaps = [b - a for a, b in itertools.pairwise(held.sheds)]
    assert len(held.sheds) <= 8, f"{len(held.sheds)} sheds in 6 h: {gaps}"
    assert all(g >= MIN_SHED_S + 120.0 for g in gaps), gaps
    assert all(b >= a for a, b in itertools.pairwise(gaps)), f"gaps shrink: {gaps}"
    assert gaps[-1] >= MAX_SHED_S, f"it settles at one retry an hour or rarer: {gaps}"


def test_with_the_hold_a_load_that_left_is_restored_once_for_good(tmp_path: Path) -> None:
    world, gov = incident(tmp_path, load_stays=False, hold=True)
    assert len(world.sheds) == 1 and len(world.restores) == 1
    took = world.restores[0] - world.sheds[0]
    assert MIN_SHED_S + 120.0 <= took <= MIN_SHED_S + 300.0, took
    assert gov.level <= Level.L1 and gov.shed_names == ()


def test_the_hold_never_changes_how_l3_is_reached(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, g1 = incident(tmp_path / "a", load_stays=True, hold=True, hours=2.0)
    _, g2 = incident(tmp_path / "b", load_stays=True, hold=False, hours=2.0)
    n = _first_l3(g1) + 1
    assert n == _first_l3(g2) + 1
    assert [(t.t_ns, t.old, t.new, t.reasons) for t in g1.transitions[:n]] == [
        (t.t_ns, t.old, t.new, t.reasons) for t in g2.transitions[:n]
    ]
