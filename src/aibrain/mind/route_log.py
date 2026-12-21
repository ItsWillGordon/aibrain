"""Router decision record (`logs/router.jsonl`) and the `/route` explanations.

A record never holds message text: the input is a keyed BLAKE2b hash plus its length, intent
slots are logged by name only (a wildcard slot is message text), and neighbours by example id.
Surfaces: `/route` (last decision) and `/route <text>` (dry run: routed, explained, never logged
or acted on). Writes are synchronous one-line appends: an async caller runs `append` through
`asyncio.to_thread` so log writes leave the loop.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import stat
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

from aibrain.mind.router import RouteContext, RouteDecision, Router, RouterConfig, neighbours_of

__all__ = [
    "HASH_KEY_BYTES",
    "THRESHOLD_KEYS",
    "RouteLog",
    "RouteLogError",
    "explain",
    "explain_dry",
    "load_hash_key",
    "record",
    "stats",
]

HASH_KEY_BYTES = 32  # the per-install BLAKE2b key; RouteLog refuses anything shorter than 16
_MIN_KEY_BYTES = 16
_PROCESS_KEY = secrets.token_bytes(HASH_KEY_BYTES)  # never-logged records only (dry runs, stats)


class RouteLogError(ValueError):
    pass


def load_hash_key(path: Path) -> bytes:
    """The per-install hash key: read from `path`, or created there (0600, O_EXCL) on first use.

    A short, non-regular, symlinked or group/world-readable file is refused, never repaired: an
    unkeyed or guessable hash would let common messages be read back from logs/router.jsonl.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(secrets.token_bytes(HASH_KEY_BYTES))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) & 0o077:
            raise RouteLogError("hash key file is not a private regular file")
        key = fh.read(HASH_KEY_BYTES + 1)
    if len(key) != HASH_KEY_BYTES:
        raise RouteLogError("hash key file has the wrong length")
    return key


THRESHOLD_KEYS: tuple[tuple[str, str], ...] = (
    ("local_first.keep_from", "keep_from"),
    ("local_first.keep_below", "keep_below"),
    ("escalate.technical_floor", "technical_floor"),
    ("escalate.planning_floor", "planning_floor"),
    ("escalate.vision_floor", "vision_floor"),
    ("escalate.complexity_step", "complexity_step"),
    ("knn.k", "k"),
)


def _hash(text: str, key: bytes) -> str:
    return hashlib.blake2b(text.encode("utf-8", "replace"), key=key, digest_size=8).hexdigest()


def record(
    d: RouteDecision, text: str, cfg: RouterConfig, *, key: bytes | None = None
) -> dict[str, object]:
    """The logs/router.jsonl line for one decision (no message text). Without a key the hash uses a
    random per-process key: such a record is for display only (dry runs, stats), never persisted."""
    if key is not None and len(key) < _MIN_KEY_BYTES:
        raise RouteLogError("route hash key shorter than 16 bytes")
    rec: dict[str, object] = {
        "ts": round(time.time(), 3),
        "route_id": d.route_id,
        "input_hash": _hash(text, _PROCESS_KEY if key is None else key),
        "input_len": len(text),
        "tier": d.tier,
        "rule_id": d.rule_id,
        "rule_ref": d.rule_ref,
        "level": d.level,
        "features": dict(d.features),
        "thresholds": {k: [getattr(cfg, attr), cfg.line(k)] for k, attr in THRESHOLD_KEYS},
        "caps": list(d.caps),
        "cascade": [],
        "outcome": None,
    }
    if d.reflex is not None:
        rec["reflex"] = d.reflex.kind.value
    if d.override is not None:
        rec["override"] = d.override.rule_id
    if d.intent is not None:
        rec["intent"] = {
            "name": d.intent.intent,
            "tool": d.intent.tool,
            "slots": sorted(k for k, _ in d.intent.args),
            "complete": d.intent.complete,
            "stub": d.intent.stub,
        }
    if d.vote is not None:
        rec["label"] = d.vote.label
        rec["confidence"] = d.vote.confidence
        rec["neighbours"] = neighbours_of(d.vote.neighbours)
        rec["scores"] = dict(d.vote.scores)
    return rec


_LABEL_WORDS: dict[str, str] = {
    "technical": "a technical question",
    "planning": "a planning task",
    "vision": "a question about what I see",
    "chat": "conversation",
    "device": "a device request",
    "memory": "a memory request",
    "safety": "a safety matter",
    "unknown": "nothing I recognise",
}


def _where(level: object) -> str:
    return "I answered it myself" if level in (None, "local") else f"I escalated it ({level})"


def _items(value: object) -> list[object]:
    return list(cast(list[object], value)) if isinstance(value, list) else []


def explain(rec: Mapping[str, object]) -> str:
    """One to three plain sentences from a record, for `/route`."""
    rid, rule, ref, level = (
        rec.get("route_id"),
        rec.get("rule_id"),
        rec.get("rule_ref"),
        rec.get("level"),
    )
    tier = rec.get("tier")
    caps = _items(rec.get("caps"))
    tail = f" Caps applied: {', '.join(str(c) for c in caps)}." if caps else ""
    if tier == "reflex":
        return f"Route {rid}: a fixed command ({rule}), handled without a model."
    if tier == "explicit":
        return f"Route {rid}: you asked for it ({rule}, {ref}), so {_where(level)}.{tail}"
    if tier == "intents":
        intent = rec.get("intent")
        name = cast(Mapping[str, object], intent).get("name") if isinstance(intent, dict) else "?"
        if level is None:
            return (
                f"Route {rid}: matched the {name} sentence pattern, so I ran it directly ({ref})."
            )
        return (
            f"Route {rid}: looked like {name} but a detail was missing or not built yet, "
            f"so {_where(level)}."
        )
    if tier == "knn":
        label = str(rec.get("label", "unknown"))
        conf = rec.get("confidence", 0.0)
        nbs = [cast(Mapping[str, object], n) for n in _items(rec.get("neighbours"))[:3]]
        near = ", ".join(f"{n.get('id')} ({n.get('sim')})" for n in nbs)
        return (
            f"Route {rid}: it looked like {_LABEL_WORDS.get(label, label)} (confidence {conf}); "
            f"rule {rule} at {ref}, so {_where(level)}.{tail} Nearest examples: {near}."
        )
    return f"Route {rid}: no classifier was available ({rule}), so {_where(level)}."


def is_why_record(rec: Mapping[str, object]) -> bool:
    """A record of the "why did you ..." question itself (never the one it asks about)."""
    intent = rec.get("intent")
    name = cast(Mapping[str, object], intent).get("name") if isinstance(intent, dict) else None
    return rec.get("reflex") == "route" or name == "ExplainRoute"


def explain_dry(router: Router, text: str, ctx: RouteContext | None = None) -> str:
    """`/route <text>`: route without logging or acting, and explain."""
    d = router.route(text, ctx)
    return "Dry run. " + explain(record(d, text, router.cfg))


def stats(records: Iterable[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Counts by tier, level and rule."""
    tiers: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    rules: Counter[str] = Counter()
    for r in records:
        tiers[str(r.get("tier"))] += 1
        levels[str(r.get("level"))] += 1
        rules[str(r.get("rule_id"))] += 1
    return {"tier": dict(tiers), "level": dict(levels), "rule": dict(rules)}


class RouteLog:
    """Appends decisions to logs/router.jsonl and keeps the recent ones for `/route`."""

    def __init__(self, path: Path | None, *, key: bytes, keep: int = 200) -> None:
        if len(key) < _MIN_KEY_BYTES:  # an empty or short key makes input_hash guessable
            raise RouteLogError("RouteLog needs a per-install hash key (load_hash_key)")
        self.path = path
        self.key = key
        self._recent: deque[dict[str, object]] = deque(maxlen=keep)
        self._lock = threading.Lock()

    def append(self, d: RouteDecision, text: str, cfg: RouterConfig) -> dict[str, object]:
        rec = record(d, text, cfg, key=self.key)
        line = json.dumps(rec, separators=(",", ":"), sort_keys=True)
        with self._lock:
            self._recent.append(rec)
            if self.path is not None:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                # owner-only: created 0600, an older looser file is tightened
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
                fd = os.open(self.path, flags, 0o600)
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        return rec

    def get(self, route_id: str = "last") -> dict[str, object] | None:
        with self._lock:
            if not self._recent:
                return None
            if route_id == "last":
                return self._recent[-1]
            for rec in reversed(self._recent):
                if rec.get("route_id") == route_id:
                    return rec
        return None

    def last_explained(self) -> dict[str, object] | None:
        """The newest decision that is not itself a "why" question."""
        with self._lock:
            for rec in reversed(self._recent):
                if not is_why_record(rec):
                    return rec
        return None

    def explain_last(self) -> str:
        rec = self.get("last")
        return "No routing decision yet." if rec is None else explain(rec)
