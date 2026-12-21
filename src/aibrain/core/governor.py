"""Core resource governor: policy levels L0 to L3 and the shedder registry.

This module is the machine-load governor and shares no code path with the body governor
(body/governor_rules.py). It never touches the stop path: EmergencyStop, the heartbeat, the
deadman and the confirmation-ticket denial logic do not import it and it cannot delay them;
`Capabilities.stop_path_degraded` is False at every level by construction.

Behaviour (one `observe(sample)` per supervisor tick, loop thread only):
- Each tick computes three nested conditions. cond1: any L1 signal (sustained pageout or swapout
  rate, compressor growth, usage AMBER) or any L2/L3 signal. cond2: L1 signals still active while
  already at L1, thermal serious, or Mac on battery over its limit, or any L3 signal. cond3:
  pressure level 4, swap growth, RSS over budget after a recycle, usage RED, thermal critical.
- Free memory (available = free + inactive + speculative + purgeable pages) is a signal
  beside those: free <= l3_free_mb is an L3 signal, <= l2_free_mb an L2 signal, <= l1_free_mb an
  L1 signal. The L1 free signal never feeds the persistence rule (it alone cannot push L1 on to
  L2); a sample without a free figure (None) raises nothing.
- Pressure level 2 alone is counted and logged, never a signal.
- The level rises to the highest k whose cond_k has held for `up_after_s` (60 s) and falls one
  level after the current level's cond has been clear for `down_after_s` (120 s).
- Rising sheds the registered shedders whose `min_level` was crossed, ranked by measured MB
  freed per second of disruption; falling restores them in reverse order.
- Restore hold: a shedder with `min_shed_s` > 0 is restored only once the level has stayed
  below its `min_level` for its hold, checked every tick (not only on a transition). The hold
  starts at `min_shed_s` and doubles, up to `max_shed_s`, each time the shedder is shed again
  within `max_shed_s` of its last restore: a shed that frees enough to clear its own L3
  signal, then a reload that brings it back, cannot flap. The levels themselves are unchanged.
  `adopt_shed` takes over a shed made before this governor started (its flag found at start-up).
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import json
import logging
import os
import tempfile
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from aibrain.core.bus import Bus
from aibrain.core.clock import Clock
from aibrain.core.events import Announce, GovernorLevelChanged, ThermalChanged
from aibrain.core.pressure import PressureSample, Thermal, UsageState

_log = logging.getLogger("aibrain.core.governor")
_NS = 1_000_000_000

TOPIC_GOVERNOR = "governor"
TOPIC_THERMAL = "thermal"
TOPIC_ANNOUNCE = "announce"
DEFAULT_DISRUPTION_S = 1.0  # used until a restore() duration has been measured
MIN_DISRUPTION_S = 0.05
RESTORE_RETRY_S = 60.0  # a restore that raised is tried again by the tick after this


class Level(enum.IntEnum):
    L0 = 0  # normal
    L1 = 1  # shed
    L2 = 2  # lean
    L3 = 3  # minimal


class WorkerKind(enum.Enum):
    NORMAL = "normal"
    OWNER_EXPLICIT = "owner_explicit"
    SAFETY = "safety"


@dataclasses.dataclass(frozen=True)
class GovernorPolicy:
    """Thresholds. The defaults were measured on the 8 GB machine this runs on."""

    pageout_pages_per_min: float = 5000.0
    swapout_pages_per_min: float = 1000.0
    # with the local model loaded (4.35 GB wired): steady-state 10-min growth max 370 MB,
    # 30 h p99 553 MB
    compressor_growth_mb: float = 600.0
    compressor_window_s: float = 600.0
    swap_growth_mb_per_h: float = 500.0
    swap_window_s: float = 3600.0
    swap_min_span_s: float = 600.0
    # swap growth counts from this many seconds after boot (kern.boottime). One measured boot:
    # swap 0 -> 909 MB by +4.5 min, flat from +5.5 min, so 900 s is about 3x the fill.
    swap_settle_s: float = 900.0
    rate_window_s: float = 30.0
    rate_min_span_s: float = 4.0
    battery_lean_after_s: float = 600.0
    up_after_s: float = 60.0
    down_after_s: float = 120.0
    announce_every_s: float = 3600.0
    # Available-memory thresholds in MB, measured on the 8 GB machine this runs on: idle
    # 1971-2029 with nothing loaded, 1299-1318 with a 1.5 GB hold. With the local model
    # loaded (4.35 GB wired) idle sits at 818-1044 (60 s floor 817, one-tick dip 677) and the
    # voice model adds about 145 MB, so l2 sits under that floor.
    l1_free_mb: int = 1600
    l2_free_mb: int = 650
    l3_free_mb: int = 600
    # A free-memory signal releases only above its threshold + this margin, so a shedder that
    # frees memory cannot flap its own signal.
    free_release_margin_mb: int = 200
    # A band is latched (held to its threshold + the margin) only after the figure has stayed
    # in it this long; until then it signals unlatched. With the local model and the voice model
    # loaded, dips under l2 lasted up to 36 s, so 45 s; under up_after_s, so a real drop is
    # latched before its level rises and sheds.
    free_latch_s: float = 45.0
    # Sawtooth guard: up to this far over a threshold pauses the band timer, and a band the
    # figure sat in for free_duty_frac of free_duty_window_s latches as well. The pause zone is
    # 10 MB: a model burst with the voice model loaded sits at 665-673 (l2 + 15..23). Duty: a
    # recorded voice session peaks at 54 % for l2 and 34 % for l3; a 40 s / 6 s sawtooth is 87 %.
    free_pause_mb: int = 10
    free_duty_window_s: float = 180.0
    free_duty_frac: float = 0.7

    @classmethod
    def from_config(cls, cfg: object) -> GovernorPolicy:
        """Take every threshold the [governor] section defines; the rest keep their defaults."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{n: getattr(cfg, n) for n in names if hasattr(cfg, n)})


@dataclasses.dataclass(frozen=True)
class Capabilities:
    """What the rest of the core may do at a level (consumers read this, never the thresholds)."""

    new_workers: str  # "any" | "owner_or_safety" | "safety"
    llama_loaded: bool
    text_reflex_dock_only: bool  # L3: text, reflexes and dock only
    motion_limited_to_stop_dock_retreat: bool
    stop_path_degraded: bool = False  # the stop path is never degraded, at any level


_CAPS = {
    Level.L0: Capabilities("any", True, False, False),
    Level.L1: Capabilities("any", True, False, False),
    Level.L2: Capabilities("owner_or_safety", True, False, False),
    Level.L3: Capabilities("safety", False, True, True),
}


def capabilities(level: Level) -> Capabilities:
    return _CAPS[level]


@dataclasses.dataclass(frozen=True)
class ThermalActions:
    stop_batch: bool  # fair: no batch jobs
    cut_vision_fps: bool  # serious
    suspend_consolidation: bool  # serious
    stop_and_text_only: bool  # critical


def thermal_actions(state: Thermal) -> ThermalActions:
    return ThermalActions(
        stop_batch=state >= Thermal.FAIR,
        cut_vision_fps=state >= Thermal.SERIOUS,
        suspend_consolidation=state >= Thermal.SERIOUS,
        stop_and_text_only=state >= Thermal.CRITICAL,
    )


class Shedder(Protocol):
    """Something that can give memory back. Workers register theirs.

    `min_level` (optional attribute, default 1) is the first level at which it is shed.
    `min_shed_s` / `max_shed_s` (optional, default 0 / `min_shed_s`): the restore hold.
    """

    name: str

    @property
    def est_mb(self) -> float: ...

    def shed(self) -> None: ...

    def restore(self) -> None: ...


@dataclasses.dataclass
class ShedStat:
    est_mb: float = 0.0  # measured: RSS before minus RSS after the last shed
    disruption_s: float = DEFAULT_DISRUPTION_S  # measured: duration of the last restore
    sheds: int = 0


class ShedBook:
    """Measured shed results, persisted to state/shedders.json."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.stats: dict[str, ShedStat] = {}

    def load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.stats = {
                str(k): ShedStat(
                    est_mb=float(v["est_mb"]),
                    disruption_s=float(v["disruption_s"]),
                    sheds=int(v.get("sheds", 0)),
                )
                for k, v in raw.items()
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            _log.warning("shedders.json unreadable, starting from defaults: %s", exc)
            self.stats = {}

    def save(self) -> None:
        if self.path is not None:
            _atomic_write_json(self.path, {k: dataclasses.asdict(v) for k, v in self.stats.items()})

    def record_shed(self, name: str, freed_mb: float) -> None:
        stat = self.stats.setdefault(name, ShedStat())
        stat.est_mb = max(0.0, freed_mb)
        stat.sheds += 1

    def record_disruption(self, name: str, seconds: float) -> None:
        self.stats.setdefault(name, ShedStat()).disruption_s = max(seconds, MIN_DISRUPTION_S)

    def score(self, name: str) -> float:
        """MB freed per second of disruption. Unmeasured shedders score 0 and go last."""
        stat = self.stats.get(name)
        if stat is None:
            return 0.0
        return stat.est_mb / max(stat.disruption_s, MIN_DISRUPTION_S)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclasses.dataclass(frozen=True)
class Transition:
    t_ns: int
    old: Level
    new: Level
    reasons: tuple[str, ...]
    shed: tuple[str, ...] = ()
    restored: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Signals:
    own1: tuple[str, ...]  # L1 signals proper
    sig2: tuple[str, ...]  # L2 signals other than persistence
    sig3: tuple[str, ...]
    free1: tuple[str, ...] = ()  # free memory at or below l1: an L1 signal, never persistence


class Governor:
    def __init__(
        self,
        clock: Clock,
        policy: GovernorPolicy | None = None,
        *,
        bus: Bus | None = None,
        rss_probe: Callable[[], float] | None = None,
        book: ShedBook | None = None,
    ) -> None:
        self._clock = clock
        self.policy = policy or GovernorPolicy()
        self._bus = bus
        self._rss_probe = rss_probe  # total RSS in MB of the processes shedders act on
        self.book = book or ShedBook()
        self._level = Level.L0
        self._level_since_ns = clock.monotonic_ns()
        self._hist: deque[tuple[int, PressureSample]] = deque()
        self._since: dict[int, int | None] = {1: None, 2: None, 3: None}
        self._clear_since: int | None = None
        self._last_sig = _Signals((), (), ())
        self._free_band = 0  # the free-memory band held (0 none, 1..3), released with a margin
        self._free_acc: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}  # seconds in each band
        self._free_on: dict[int, bool] = {1: False, 2: False, 3: False}  # its timer is running
        self._free_last_ns: int | None = None
        self._shedders: list[Shedder] = []
        self._shed_order: list[str] = []
        # restore hold, by shedder name: last tick at or above its min_level (or the
        # adoption), earliest restore of an adopted shed, last restore, re-sheds in a row
        self._above_ns: dict[str, int] = {}
        self._not_before_ns: dict[str, int] = {}
        self._restored_ns: dict[str, int] = {}
        self._strikes: dict[str, int] = {}
        self._thermal = Thermal.NOMINAL
        self._announced: dict[str, int] = {}
        self._reasons: tuple[str, ...] = ()
        self.pressure2_samples = 0
        self.transitions: list[Transition] = []

    # properties --------------------------------------------------------------------------------

    @property
    def level(self) -> Level:
        return self._level

    @property
    def capabilities(self) -> Capabilities:
        return capabilities(self._level)

    @property
    def thermal(self) -> Thermal:
        return self._thermal

    @property
    def shed_names(self) -> tuple[str, ...]:
        return tuple(self._shed_order)

    def admit_worker(self, kind: WorkerKind) -> bool:
        """May a new hosted-model worker start? L2: owner-explicit or safety. L3: safety only."""
        mode = self.capabilities.new_workers
        if mode == "any":
            return True
        if mode == "owner_or_safety":
            return kind in (WorkerKind.OWNER_EXPLICIT, WorkerKind.SAFETY)
        return kind is WorkerKind.SAFETY

    # shedders ----------------------------------------------------------------------------------

    def register(self, shedder: Shedder) -> None:
        if any(s.name == shedder.name for s in self._shedders):
            raise ValueError(f"shedder already registered: {shedder.name}")
        self._shedders.append(shedder)

    def ranked_shedders(self) -> list[Shedder]:
        """Best first: most measured MB freed per second of disruption, name as tie-break."""
        return sorted(self._shedders, key=lambda s: (-self.book.score(s.name), s.name))

    @staticmethod
    def _min_level(shedder: Shedder) -> int:
        return int(getattr(shedder, "min_level", 1))

    def hold_s(self, shedder: Shedder) -> float:
        """The current restore hold: `min_shed_s` doubled per re-shed in a row, at most
        `max_shed_s`; 0 for a shedder without one (restored on the way down, as before)."""
        lo = max(0.0, float(getattr(shedder, "min_shed_s", 0.0)))
        hi = max(lo, float(getattr(shedder, "max_shed_s", lo)))
        return min(lo * 2.0 ** self._strikes.get(shedder.name, 0), hi)

    def _restore_due(self, shedder: Shedder, now: int) -> bool:
        name = shedder.name
        if now < self._not_before_ns.get(name, now):
            return False
        return now - self._above_ns.get(name, now) >= int(self.hold_s(shedder) * _NS)

    def adopt_shed(self, name: str, *, age_s: float = 0.0) -> bool:
        """Take over a shed made before this governor started (its flag found at start-up: a
        supervisor restart during a shed, or the owner's own shed). It is restored like any
        other: once the level has stayed below its min_level for the hold. The governor cannot
        vouch for the level before it started, so the hold counts from now, and the restore also
        waits until it has watched one full swap span plus `up_after_s` (every L3 signal live).
        `age_s` (the flag's age) is logged only. False if unknown or already shed."""
        s = next((x for x in self._shedders if x.name == name), None)
        if s is None or name in self._shed_order:
            return False
        now = self._clock.monotonic_ns()
        self._shed_order.append(name)
        self._above_ns[name] = now
        warm = self.policy.swap_min_span_s + self.policy.up_after_s
        self._not_before_ns[name] = now + int(warm * _NS)
        _log.info(
            "governor adopted shed %s (flag age %.0f s); restore below L%d after %.0f s",
            name,
            max(0.0, age_s),
            self._min_level(s),
            max(warm, self.hold_s(s)),
        )
        return True

    # the tick ----------------------------------------------------------------------------------

    def observe(self, sample: PressureSample) -> Transition | None:
        now = self._clock.monotonic_ns()
        self._push(now, sample)
        self._track_thermal(sample)
        if sample.pressure_level == 2:
            self.pressure2_samples += 1
            if self.pressure2_samples == 1:
                _log.info("memory pressure level 2 seen: expected in engaged use, no action")
        sig = self._signals(now, sample)
        self._update_since(now, sig)
        old = self._level
        up = self._rise_target(now)
        if up > self._level:
            self._level = up
            self._level_since_ns = now
            self._clear_since = None
            self._update_since(now, self._signals(now, sample))  # persistence clock starts now
        elif self._level > Level.L0:
            self._maybe_fall(now)
        self._mark_above(now)
        if self._level == old:
            self._restore_held(now)
            return None
        return self._transition(now, old, sig)

    def _mark_above(self, now: int) -> None:
        """Restart the hold of every shed shedder whose min_level the level still reaches."""
        for s in self._shedders:
            if s.name in self._shed_order and self._level >= self._min_level(s):
                self._above_ns[s.name] = now

    def _restore_held(self, now: int) -> None:
        """A held shedder whose hold ran out while the level stayed put."""
        if not any(
            s.name in self._shed_order and self._min_level(s) > self._level for s in self._shedders
        ):
            return
        done = self._restore_for(self._level, now)
        if done:
            _log.info("governor %s held restore restored=%s", self._level.name, ",".join(done))

    def _push(self, now: int, sample: PressureSample) -> None:
        if self._hist:
            last = self._hist[-1][1]
            if sample.pageouts < last.pageouts or sample.swapouts < last.swapouts:
                self._hist.clear()  # counters restarted (reboot): old deltas are meaningless
        self._hist.append((now, sample))
        horizon = now - int(
            (max(self.policy.swap_window_s, self.policy.compressor_window_s) + 1) * _NS
        )
        while len(self._hist) > 1 and self._hist[0][0] < horizon:
            self._hist.popleft()

    def _oldest_within(self, now: int, window_s: float) -> tuple[int, PressureSample]:
        cutoff = now - int(window_s * _NS)
        for entry in self._hist:
            if entry[0] >= cutoff:
                return entry
        # unreachable from observe(): it appends (now, sample) before every call, so the newest
        # entry always passes the cutoff; kept as a safe answer for a future caller
        return self._hist[-1]  # pragma: no cover

    def _rate_per_min(self, now: int, cur: PressureSample, field: str) -> float:
        t0, old = self._oldest_within(now, self.policy.rate_window_s)
        dt = (now - t0) / _NS
        if dt < self.policy.rate_min_span_s:
            return 0.0
        return (getattr(cur, field) - getattr(old, field)) * 60.0 / dt

    def _signals(self, now: int, s: PressureSample) -> _Signals:
        p = self.policy
        own1: list[str] = []
        if self._rate_per_min(now, s, "pageouts") > p.pageout_pages_per_min:
            own1.append("pageout_rate")
        if self._rate_per_min(now, s, "swapouts") > p.swapout_pages_per_min:
            own1.append("swapout_rate")
        base_c = self._settled_baseline(now, s, p.compressor_window_s)
        if (
            base_c is not None
            and s.compressor_mb - base_c[1].compressor_mb > p.compressor_growth_mb
        ):
            own1.append("compressor_growth")
        if s.usage is UsageState.AMBER:
            own1.append("usage_amber")
        sig2: list[str] = []
        if s.thermal >= Thermal.SERIOUS:
            sig2.append("thermal_serious")
        if s.on_battery_s > p.battery_lean_after_s:
            sig2.append("on_battery")
        sig3: list[str] = []
        free1: list[str] = []
        band = self._free_band_for(s.free_mb, now)
        if band == 3:
            sig3.append("free_l3")
        elif band == 2:
            sig2.append("free_l2")
        elif band == 1:
            free1.append("free_l1")
        if s.pressure_level >= 4:
            sig3.append("pressure_4")
        base = self._settled_baseline(now, s, p.swap_window_s)
        if base is not None:
            t_old, old_s = base
            span = (now - t_old) / _NS
            grown = s.swap_used_mb - old_s.swap_used_mb
            if span >= p.swap_min_span_s:
                if grown * 3600.0 / span > p.swap_growth_mb_per_h:
                    sig3.append("swap_growth")
            elif (
                p.swap_settle_s > 0.0  # 0: no settle point, the rule exactly as before
                and s.uptime_s is not None
                and s.uptime_s - p.swap_settle_s < p.swap_min_span_s
            ):
                # just after the settle point the window is shorter than the min span: growth
                # since the settle point counts once it exceeds what the hourly limit allows over
                # a whole min span (83 MB at 500 MB/h and 600 s), so detection starts at the
                # settle point; a short span never extrapolates a few MB of jitter into a rate
                if grown > p.swap_growth_mb_per_h * p.swap_min_span_s / 3600.0:
                    sig3.append("swap_growth")
        if s.rss_over_budget:
            sig3.append("rss_over_budget")
        if s.usage is UsageState.RED:
            sig3.append("usage_red")
        if s.thermal >= Thermal.CRITICAL:
            sig3.append("thermal_critical")
        return _Signals(tuple(own1), tuple(sig2), tuple(sig3), tuple(free1))

    def _settled_baseline(
        self, now: int, s: PressureSample, window_s: float
    ) -> tuple[int, PressureSample] | None:
        """The growth baseline for swap and compressor: the oldest sample in the window taken
        after the boot settle window (the local model fills ~850 MB of swap and ~1.3 GB of
        compressor in the first five minutes after a boot, a one-off that held L3 for an hour).
        None while this sample is inside the settle window. A sample without an uptime (unknown)
        counts as settled, so the rules work as before. For swap, `_signals` checks the growth
        since the settle point until the window spans swap_min_span_s (no blind 10 min)."""
        settle = self.policy.swap_settle_s
        if s.uptime_s is not None and s.uptime_s < settle:
            return None
        cutoff = now - int(window_s * _NS)
        for entry in self._hist:
            up = entry[1].uptime_s
            if entry[0] >= cutoff and (up is None or up >= settle):
                return entry
        return None  # pragma: no cover - the current sample is settled and in the window

    def _free_band_for(self, free_mb: float | None, now: int) -> int:
        """The free-memory band (0 none, 1..3). It signals at the thresholds at once. A band the
        figure has stayed in for `free_latch_s` is latched: released only above its threshold +
        the margin, so memory a shedder frees cannot clear the signal that caused the shed (a
        shed/reload loop). A shorter dip is never latched (a 2 s dip under l2 with the voice model
        loaded otherwise held L2 for good). A sawtooth cannot dodge the latch: a
        figure up to `free_pause_mb` over the threshold pauses the band's timer instead of
        resetting it, and a band the figure sat in for `free_duty_frac` of the last
        `free_duty_window_s` latches too. A missing figure resets everything."""
        p = self.policy
        dt = 0.0 if self._free_last_ns is None else (now - self._free_last_ns) / _NS
        self._free_last_ns = now  # a second call in the same tick adds nothing
        if free_mb is None:
            self._free_band = 0
            self._free_acc = {1: 0.0, 2: 0.0, 3: 0.0}
            self._free_on = {1: False, 2: False, 3: False}
            return 0
        limits = {1: p.l1_free_mb, 2: p.l2_free_mb, 3: p.l3_free_mb}
        raw = 0
        latched = 0
        for k in (1, 2, 3):
            if free_mb <= limits[k]:
                raw = k
                if self._free_on[k]:
                    self._free_acc[k] += dt
                self._free_on[k] = True
                if (
                    self._free_acc[k] >= p.free_latch_s
                    or self._free_duty(now, limits[k]) >= p.free_duty_frac
                ):
                    latched = k
            elif not (self._free_on[k] and free_mb <= limits[k] + p.free_pause_mb):
                self._free_on[k] = False  # well over the threshold: the timer resets
                self._free_acc[k] = 0.0
        held = self._free_band
        if held > latched and free_mb <= limits[held] + p.free_release_margin_mb:
            latched = held
        self._free_band = latched
        return max(raw, latched)

    def _free_duty(self, now: int, limit: float) -> float:
        """Share of the samples in the last `free_duty_window_s` at or under `limit` (a missing
        figure counts as over); 0 until the history spans the whole window."""
        window = int(self.policy.free_duty_window_s * _NS)
        inside = [s for t, s in self._hist if t >= now - window]
        if not self._hist or now - self._hist[0][0] < window:
            return 0.0
        under = sum(1 for s in inside if s.free_mb is not None and s.free_mb <= limit)
        return under / len(inside)

    def _conds(self, sig: _Signals) -> dict[int, bool]:
        persist = bool(sig.own1) and self._level >= Level.L1
        c3 = bool(sig.sig3)
        c2 = c3 or persist or bool(sig.sig2)
        c1 = c2 or bool(sig.own1) or bool(sig.free1)
        return {1: c1, 2: c2, 3: c3}

    def _update_since(self, now: int, sig: _Signals) -> None:
        for k, active in self._conds(sig).items():
            if not active:
                self._since[k] = None
            elif self._since[k] is None:
                self._since[k] = now
        self._last_sig = sig

    def _rise_target(self, now: int) -> Level:
        need = int(self.policy.up_after_s * _NS)
        best = Level.L0
        for k in (1, 2, 3):
            since = self._since[k]
            if since is not None and now - since >= need:
                best = Level(k)
        return best

    def _maybe_fall(self, now: int) -> None:
        cond = self._conds(self._last_sig)[int(self._level)]
        if cond:
            self._clear_since = None
            return
        if self._clear_since is None:
            self._clear_since = now
        if now - self._clear_since >= int(self.policy.down_after_s * _NS):
            self._level = Level(int(self._level) - 1)
            self._level_since_ns = now
            self._clear_since = None

    def _track_thermal(self, sample: PressureSample) -> None:
        if sample.thermal == self._thermal:
            return
        self._thermal = sample.thermal
        _log.info("thermal state %s", sample.thermal.name)
        self._publish(
            TOPIC_THERMAL,
            ThermalChanged(
                ts_ns=self._clock.time_ns(), trace_id=uuid.uuid4().hex, level=sample.thermal.name
            ),
        )

    # transitions -------------------------------------------------------------------------------

    def _transition(self, now: int, old: Level, sig: _Signals) -> Transition:
        new = self._level
        reasons = sig.sig3 + sig.sig2 + sig.own1 + sig.free1 if new > old else ()
        self._reasons = reasons
        shed: list[str] = []
        restored: list[str] = []
        if new > old:
            shed = self._shed_for(old, new, now)
        else:
            restored = self._restore_for(new, now)
        tr = Transition(now, old, new, reasons, tuple(shed), tuple(restored))
        self.transitions.append(tr)
        _log.info(
            "governor %s -> %s reasons=%s shed=%s restored=%s",
            old.name,
            new.name,
            ",".join(reasons) or "clear",
            ",".join(shed) or "-",
            ",".join(restored) or "-",
        )
        self._publish(
            TOPIC_GOVERNOR,
            GovernorLevelChanged(
                ts_ns=self._clock.time_ns(), trace_id=uuid.uuid4().hex, level=new.name
            ),
        )
        self._announce(now, new)
        return tr

    def _shed_for(self, old: Level, new: Level, now: int | None = None) -> list[str]:
        now = self._clock.monotonic_ns() if now is None else now
        done: list[str] = []
        for s in self.ranked_shedders():
            if s.name in self._shed_order or not old < self._min_level(s) <= new:
                continue
            before = self._rss_probe() if self._rss_probe else None
            try:
                s.shed()
            except Exception:
                _log.exception("shedder %s failed to shed", s.name)
                continue
            if before is not None and self._rss_probe is not None:
                self.book.record_shed(s.name, before - self._rss_probe())
            self._shed_order.append(s.name)
            self._above_ns[s.name] = now
            last = self._restored_ns.get(s.name)
            # shed again within max_shed_s of its last restore: the restore did not hold
            window = int(float(getattr(s, "max_shed_s", 0.0)) * _NS)
            again = last is not None and now - last < window
            self._strikes[s.name] = min(self._strikes.get(s.name, 0) + 1, 16) if again else 0
            done.append(s.name)
        if done:
            self._save_book()
        return done

    def _restore_for(self, new: Level, now: int | None = None) -> list[str]:
        now = self._clock.monotonic_ns() if now is None else now
        by_name = {s.name: s for s in self._shedders}
        done: list[str] = []
        for name in reversed(list(self._shed_order)):
            s = by_name.get(name)
            if s is None or self._min_level(s) <= new or not self._restore_due(s, now):
                continue
            t0 = self._clock.monotonic_ns()
            try:
                s.restore()
            except Exception:
                _log.exception("shedder %s failed to restore", name)
                # retried by the tick, not on every one of them
                self._not_before_ns[name] = now + int(max(self.hold_s(s), RESTORE_RETRY_S) * _NS)
                continue
            spent = (self._clock.monotonic_ns() - t0) / _NS
            if spent > 0:
                self.book.record_disruption(name, spent)
            self._shed_order.remove(name)
            self._above_ns.pop(name, None)
            self._not_before_ns.pop(name, None)
            self._restored_ns[name] = now
            done.append(name)
        if done:
            self._save_book()
        return done

    def record_shed_result(self, name: str, rss_before_mb: float, rss_after_mb: float) -> None:
        """For shedders whose memory returns after shed() has already returned (async unload)."""
        self.book.record_shed(name, rss_before_mb - rss_after_mb)
        self._save_book()

    def _save_book(self) -> None:
        try:
            self.book.save()
        except OSError as exc:
            _log.warning("could not write shedders.json: %s", exc)

    def _announce(self, now: int, level: Level) -> None:
        key = f"governor.{level.name.lower()}"
        last = self._announced.get(key)
        if last is not None and now - last < int(self.policy.announce_every_s * _NS):
            return
        self._announced[key] = now
        self._publish(
            TOPIC_ANNOUNCE,
            Announce(
                ts_ns=self._clock.time_ns(),
                trace_id=uuid.uuid4().hex,
                kind="governor",
                text_key=key,
                args={"level": level.name},
            ),
        )

    def _publish(self, topic: str, event: Any) -> None:
        if self._bus is not None:
            self._bus.publish(topic, event)

    # state file --------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """What the sampler writes to state/governor.json."""
        return {
            "level": self._level.name,
            "since_s": (self._clock.monotonic_ns() - self._level_since_ns) / _NS,
            "reasons": list(self._reasons),
            "thermal": self._thermal.name,
            "pressure2_samples": self.pressure2_samples,
            "shed": list(self._shed_order),
            "capabilities": dataclasses.asdict(self.capabilities),
        }

    def write_state(self, path: Path) -> None:
        _atomic_write_json(path, self.snapshot())
