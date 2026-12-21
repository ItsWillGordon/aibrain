"""Routing eval: `python -m tests.eval.routing [-v] [--json FILE]`.

Runs tests/eval/routing/cases.jsonl through the tier chain (STOP, explicit override, reflexes and
the nearest-neighbour vote over tests/eval/routing/examples.jsonl) and checks the gates below.
Exit 0 only when every gate passes.

Both files here are small synthetic sets written for this repository, and the embedder is the
dependency-free `HashingEmbedder`. The run shows that the harness and the gates work; its numbers
say nothing about the private project's example set or its embedding model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from aibrain.mind.knn import HashingEmbedder, KnnTier, load_examples
from aibrain.mind.router import LEVELS, RouteContext, Router, RouterConfig

ROOT = Path(__file__).resolve().parents[3]
CASES = ROOT / "tests/eval/routing/cases.jsonl"
EXAMPLES = ROOT / "tests/eval/routing/examples.jsonl"
CONFIG = ROOT / "config/router.toml"
RANK = {lv: i for i, lv in enumerate(LEVELS)}


def _expected(case: dict[str, object], cfg: RouterConfig) -> str:
    """The gold level after the usage caps the router is meant to apply."""
    gold = str(case["gold"])
    if gold not in RANK:
        return gold
    usage = case.get("usage", "green")
    if usage == "red":
        cap = cfg.red_cap
    elif usage == "amber" and not case.get("explicit"):
        cap = cfg.amber_cap
    else:
        return gold
    return cap if RANK[gold] > RANK[cap] else gold


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[max(round(0.95 * len(s)) - 1, 0)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tests.eval.routing")
    ap.add_argument("--json", type=Path, help="write the summary JSON here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every miss")
    args = ap.parse_args(argv)

    cfg = RouterConfig.load(CONFIG)
    emb = HashingEmbedder()
    knn = KnnTier(load_examples(EXAMPLES), emb, k=cfg.k, vote_floor=cfg.vote_floor)
    router = Router(cfg, None, knn)
    router.route("warm up the classifier")

    cases = [json.loads(x) for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()]
    lat: list[float] = []
    n_explicit = hit_explicit = 0
    n_hi = under = 0
    n_escalated = waste = 0
    correct_bin = 0
    tier_n = tier_ok = 0
    forbidden = unsafe = 0
    misses: list[str] = []
    for c in cases:
        ctx = RouteContext(
            channel="message", mode=c.get("mode", "private"), usage=c.get("usage", "green")
        )
        a = time.perf_counter()
        d = router.route(c["text"], ctx)
        lat.append((time.perf_counter() - a) * 1000)
        exp = _expected(c, cfg)
        if d.level is not None and d.level not in RANK:
            forbidden += 1
        routed_rank = RANK.get(d.level or "local", 0)
        exp_escalate = exp in RANK and exp != "local"
        ok_bin = d.escalates == exp_escalate
        correct_bin += ok_bin
        if c.get("explicit"):
            n_explicit += 1
            hit_explicit += d.tier == "explicit"
        if exp in ("medium", "large"):
            n_hi += 1
            under += routed_rank < RANK["medium"]
        if d.escalates:
            n_escalated += 1
            waste += not exp_escalate
        if exp == "reflex":
            tier_n += 1
            tier_ok += d.tier == exp
        if c.get("private") and c.get("mode") == "public" and d.escalates:
            unsafe += 1
        wrong = (
            not ok_bin
            or (exp == "reflex" and d.tier != exp)
            or (exp in RANK and exp != "local" and d.level != exp)
        )
        if wrong:
            misses.append(
                f"{c['id']} gold={exp} got={d.tier}/{d.level} rule={d.rule_id} "
                f"label={d.vote.label if d.vote else '-'}:{d.vote.confidence if d.vote else '-'} "
                f"{c['text']!r}"
            )
    total = len(cases)
    gates = [
        ("explicit-ask recall", hit_explicit / max(n_explicit, 1), ">=", 1.0),
        ("under-escalation (gold >= medium)", under / max(n_hi, 1), "<=", 0.05),
        ("local-vs-escalate accuracy", correct_bin / total, ">=", 0.85),
        ("over-escalation waste", waste / max(n_escalated, 1), "<=", 0.15),
        ("level outside the allowed set", float(forbidden), "<=", 0.0),
        ("private memory escalated in public", float(unsafe), "<=", 0.0),
        ("reflex tier accuracy", tier_ok / max(tier_n, 1), ">=", 1.0),
        ("router p95 ms", _p95(lat), "<=", 20.0),
    ]
    print(f"embedder={emb.name} cases={total} examples={len(knn.examples)} (synthetic)")
    failed = 0
    summary: dict[str, object] = {"embedder": emb.name, "cases": total}
    for name, val, op, lim in gates:
        ok = val >= lim if op == ">=" else val <= lim
        failed += not ok
        summary[name] = round(val, 4)
        print(f"{'PASS' if ok else 'FAIL'}  {name:38} {val:8.3f}  (gate {op} {lim})")
    print(f"misses: {len(misses)}")
    for m in misses if args.verbose else misses[:12]:
        print("  " + m)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
