"""Nearest-neighbour routing tier: labelled examples, cosine k-nearest weighted vote.

An embedder is anything with `encode(texts)`. The private project loads a small static embedding
model from a LOCAL directory and never fetches from the network, so a missing model makes the tier
unavailable (the router then stays local) instead of downloading. That loader is not published
here. `HashingEmbedder` is the deterministic, dependency-free stand-in used by the tests and the
eval in this repository; its numbers say nothing about the real model's.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import operator
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from aibrain.mind.router import LEVELS, Level, Neighbour, Vote, normalise_free

__all__ = [
    "LABELS",
    "Embedder",
    "EmbedderUnavailableError",
    "Example",
    "HashingEmbedder",
    "KnnTier",
    "load_examples",
]

LABELS: tuple[str, ...] = ("chat", "device", "memory", "vision", "planning", "technical", "safety")
_RANK: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}


class EmbedderUnavailableError(RuntimeError):
    """The embedder cannot load (package or local model files missing)."""


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


_STOP_WORDS = frozenset(
    "a an the to of in on at for is are be it this that my me i you your please can could would "
    "will just and or with robot do does what".split()
)
_SUFFIX = re.compile(r"(?:ing|ed|es|s)$")


class HashingEmbedder:
    """Deterministic hashed bag of words, word bigrams and character 4-grams (signed, L2-normed)."""

    def __init__(self, dim: int = 512) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = [w for w in normalise_free(text).split() if w not in _STOP_WORDS]
        stems = [_SUFFIX.sub("", w) if len(w) > 4 else w for w in words]
        feats: list[tuple[str, float]] = [("w:" + w, 1.0) for w in stems]
        feats += [(f"b:{a}_{b}", 0.7) for a, b in itertools.pairwise(stems)]
        for w in stems:
            padded = f"<{w}>"
            feats += [("c:" + padded[i : i + 4], 0.25) for i in range(max(len(padded) - 3, 1))]
        return feats

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                vec[h % self.dim] += weight if (h >> 63) & 1 else -weight
            out.append(vec)
        return out


def _unit(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec] if n > 0 else vec


@dataclass(frozen=True)
class Example:
    example_id: str
    text: str
    label: str
    level: Level


def load_examples(path: str | Path) -> list[Example]:
    """Read an examples file (JSON lines): each row needs id, text, a known label and level."""
    rows: list[Example] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = cast(dict[str, object], json.loads(line))
        eid, text, label, level = raw.get("id"), raw.get("text"), raw.get("label"), raw.get("level")
        if not isinstance(eid, str) or not isinstance(text, str) or eid in seen:
            raise ValueError(f"{path}:{n}: needs a unique string id and a text")
        if label not in LABELS:
            raise ValueError(f"{path}:{n}: unknown label {label!r}")
        if not isinstance(level, str) or level not in _RANK:
            raise ValueError(f"{path}:{n}: level {level!r} is not one of {LEVELS}")
        seen.add(eid)
        rows.append(Example(eid, text, cast(str, label), cast(Level, level)))
    return rows


class KnnTier:
    """Cosine k-NN weighted vote over the labelled examples, embedded once on first use."""

    def __init__(
        self,
        examples: Sequence[Example],
        embedder: Embedder,
        *,
        k: int = 5,
        vote_floor: float = 0.05,
    ) -> None:
        self.examples = tuple(examples)
        self.embedder = embedder
        self.k = k
        self.vote_floor = vote_floor
        self._matrix: list[list[float]] | None = None
        self._lock = threading.Lock()
        self.unavailable: str | None = None

    def _ensure(self) -> list[list[float]] | None:
        if self._matrix is None and self.unavailable is None:
            with self._lock:
                if self._matrix is None and self.unavailable is None:
                    try:
                        vecs = self.embedder.encode([e.text for e in self.examples])
                    except EmbedderUnavailableError as exc:
                        self.unavailable = str(exc)
                        return None
                    self._matrix = [_unit(v) for v in vecs]
        return self._matrix

    def classify(self, text: str) -> Vote | None:
        matrix = self._ensure()
        if matrix is None or not matrix:
            return None
        q = _unit(self.embedder.encode([text])[0])
        sims = [sum(map(operator.mul, q, row, strict=False)) for row in matrix]
        # Highest similarity first; ties broken by example id so the vote is deterministic.
        order = sorted(range(len(sims)), key=lambda i: (-sims[i], self.examples[i].example_id))
        top = order[: self.k]
        neighbours = tuple(
            Neighbour(
                self.examples[i].example_id, sims[i], self.examples[i].label, self.examples[i].level
            )
            for i in top
        )
        weights: dict[str, float] = {}
        for nb in neighbours:
            if nb.similarity >= self.vote_floor:
                weights[nb.label] = weights.get(nb.label, 0.0) + nb.similarity
        total = sum(weights.values())
        if total <= 0:
            return Vote("unknown", 0.0, None, neighbours, ())
        scores = sorted(((lb, w / total) for lb, w in weights.items()), key=lambda t: (-t[1], t[0]))
        label, conf = scores[0]
        lv: dict[str, float] = {}
        for nb in neighbours:
            if nb.label == label and nb.similarity >= self.vote_floor:
                lv[nb.level] = lv.get(nb.level, 0.0) + nb.similarity
        # Speed bias: on a tie the lower level wins.
        level = min(lv, key=lambda x: (-lv[x], _RANK[x])) if lv else None
        return Vote(
            label,
            round(conf, 4),
            cast(Level | None, level),
            neighbours,
            tuple((lb, round(s, 4)) for lb, s in scores),
        )
