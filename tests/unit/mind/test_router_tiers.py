"""Router tier chain: explicit override, STOP precedence, config, kNN, log, `/route`."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from aibrain.mind import router as r
from aibrain.mind.knn import (
    EmbedderUnavailableError,
    Example,
    HashingEmbedder,
    KnnTier,
    load_examples,
)
from aibrain.mind.route_log import RouteLog, explain, explain_dry, record, stats
from aibrain.mind.router import (
    LEVELS,
    ConfigError,
    IntentHit,
    Neighbour,
    RouteContext,
    Router,
    RouterConfig,
    Vote,
    match_explicit,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "config/router.toml"
EXAMPLES = ROOT / "tests/eval/routing/examples.jsonl"
CASES = ROOT / "tests/eval/routing/cases.jsonl"


@pytest.fixture(scope="module")
def cfg() -> RouterConfig:
    return RouterConfig.load(CFG_PATH)


# --- explicit override: 100 % recall over a paraphrase table ---------------------------------
PARAPHRASES: list[tuple[str, str]] = [
    ("escalate this", "medium"),
    ("Escalate this.", "medium"),
    ("ESCALATE THIS!!!", "medium"),
    ("escalate   this   what time zones are", "medium"),
    ("please escalate this about the invoice", "medium"),
    ("can you escalate this for me?", "medium"),
    ("Robot, escalate this: is this mushroom edible?", "medium"),
    ("escalate this's opinion on this", "medium"),
    ("i don't know, escalate this", "medium"),
    ("escalate\u200b this", "medium"),  # zero-width space
    ("escalate t\u200bhis", "medium"),
    ("escalate \uff54\uff48\uff49\uff53", "medium"),  # fullwidth "this" (NFKC)
    ("\u201cescalate this\u201d please", "medium"),  # curly quotes
    ("use the medium model", "medium"),
    ("Use the medium model to check my maths", "medium"),
    ("use the large model", "large"),
    ("please use the large model about the contract", "large"),
    ("use the small model for a synonym", "small"),
    ("work slowly", "large"),
    ("work thoroughly", "large"),
    ("work closely", "large"),
    ("work on this slowly", "large"),
    ("work on that thoroughly", "large"),
    ("work on it closely", "large"),
    ("Work really closely about this", "large"),
    ("work very thoroughly about the wording", "large"),
    ("no idea. WORK CLOSELY.", "large"),
    ("give it everything", "large"),
    ("Give it everything you have", "large"),
    ("long form", "large"),
    ("long-form this one", "large"),
    ("longform: plan the launch", "large"),
    ("Long form, please", "large"),
    ("do you know any riddles. wait, escalate this for one", "medium"),
    ("x" * 300 + " escalate this", "medium"),  # past the 256-character reflex cap
]


@pytest.mark.parametrize(("text", "level"), PARAPHRASES)
def test_explicit_override_recall(cfg: RouterConfig, text: str, level: str) -> None:
    ov = match_explicit(text, cfg)
    assert ov is not None, text
    assert ov.level == level
    d = Router(cfg).route(text)
    assert d.tier == "explicit"
    assert d.level == level
    assert d.rule_ref.startswith("router.toml:")


@pytest.mark.parametrize(
    "text",
    [
        "don't escalate this",
        "never escalate this about this",
        "did you escalate this?",
        "why did you escalate this",
    ],
)
def test_negated_or_past_override_is_not_an_ask(cfg: RouterConfig, text: str) -> None:
    assert match_explicit(text, cfg) is None


@pytest.mark.parametrize(
    "text",
    [
        "I work closely drives fail more than SSDs",
        "i didn't work thoroughly about dinner",
        "we did not work closely enough about the budget",
        "i work thoroughly about these things",
        "can you not escalate this, just answer",
        "could you not escalate this",
        "I work closely about music",
        "we had to work closely last year",
    ],
)
def test_ordinary_sentences_are_not_overrides(cfg: RouterConfig, text: str) -> None:
    """A "work ..." inside a sentence, and "you not ask", once routed to large/medium."""
    assert match_explicit(text, cfg) is None
    assert Router(cfg).route(text).tier != "explicit"


@pytest.mark.parametrize(
    "text",
    [
        "robot, work closely about the report",
        "please work thoroughly about my reply",
        "could you work on this slowly and get back to me",
        "for the launch plan, work thoroughly",
        "no idea... work closely about it",
        "why not escalate this",
        "work closely; then ask me",
        "work closely about this",
        "no. work very closely",
        "robot, work closely about my plan",
        "please work really closely about it",
    ],
)
def test_clause_start_and_addressed_phrase_still_overrides(cfg: RouterConfig, text: str) -> None:
    assert match_explicit(text, cfg) is not None


def test_every_eval_explicit_case_is_caught(cfg: RouterConfig) -> None:
    cases = [json.loads(x) for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()]
    explicit = [c for c in cases if c.get("explicit")]
    assert len(explicit) >= 8
    missed = [c["text"] for c in explicit if match_explicit(c["text"], cfg) is None]
    assert missed == []


# --- STOP precedence --------------------------------------------------------------------------
class _Boom:
    def match(self, text: str) -> IntentHit | None:
        raise AssertionError("a later tier ran before STOP returned")

    def classify(self, text: str) -> Vote | None:
        raise AssertionError("a later tier ran before STOP returned")


@pytest.mark.parametrize("text", [*sorted(r.STOP_PHRASES), "Stop!", "robot, stop", "/stop"])
def test_stop_wins_before_every_tier(cfg: RouterConfig, text: str) -> None:
    boom = _Boom()
    d = Router(cfg, boom, boom).route(text, RouteContext(usage="red", mode="public"))
    assert (d.tier, d.rule_id, d.level) == ("reflex", "reflex.stop", None)
    assert d.reflex == r.Reflex(r.ReflexKind.STOP)


def test_explicit_runs_before_other_reflexes_and_tiers(cfg: RouterConfig) -> None:
    boom = _Boom()
    d = Router(cfg, boom, boom).route("status. escalate this")
    assert d.tier == "explicit"
    d2 = Router(cfg, boom, boom).route("status")
    assert d2.rule_id == "reflex.status"


def test_reflex_kinds_unchanged() -> None:
    assert r.match("stop", "message") == r.Reflex(r.ReflexKind.STOP)
    # the override is a router tier, not a reflex
    assert r.match("escalate this", "message") is None


# --- config loading -------------------------------------------------------------------------
def test_thresholds_load_with_their_lines(cfg: RouterConfig) -> None:
    lines = CFG_PATH.read_text(encoding="utf-8").splitlines()
    for key, attr, value in [
        ("local_first.keep_from", "keep_from", 0.35),
        ("local_first.keep_below", "keep_below", 0.65),
        ("escalate.technical_floor", "technical_floor", 0.75),
        ("escalate.planning_floor", "planning_floor", 0.72),
        ("escalate.vision_floor", "vision_floor", 0.68),
    ]:
        assert getattr(cfg, attr) == value
        n = cfg.line(key)
        assert lines[n - 1].strip().startswith(key.split(".")[1] + " ="), key
    assert cfg.k == 7
    assert cfg.embedder == "example-static-embedder"
    first = cfg.explicit[0]
    assert lines[first.line - 1].strip() == "[[explicit.rules]]"


def _raw() -> dict[str, object]:
    import tomllib

    return tomllib.loads(CFG_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("bad", ["xlarge", "best", "model-large", "", "XLARGE"])
@pytest.mark.parametrize("where", ["rule", "default", "amber", "red"])
def test_forbidden_levels_are_load_errors(bad: str, where: str) -> None:
    data = _raw()
    if where == "rule":
        data["explicit"]["rules"][0]["level"] = bad  # type: ignore[index]
    elif where == "default":
        data["escalate"]["fallback_level"] = bad  # type: ignore[index]
    else:
        data["usage"][f"{where}_cap"] = bad  # type: ignore[index]
    with pytest.raises(ConfigError):
        RouterConfig.from_dict(data)


def test_bad_bias_and_missing_table_are_load_errors() -> None:
    data = _raw()
    data["local_first"] = {"keep_from": 0.8, "keep_below": 0.4}
    with pytest.raises(ConfigError):
        RouterConfig.from_dict(data)
    data = _raw()
    del data["knn"]
    with pytest.raises(ConfigError):
        RouterConfig.from_dict(data)


class _FixedVote:
    def __init__(self, vote: Vote | None) -> None:
        self.vote = vote

    def classify(self, text: str) -> Vote | None:
        return self.vote


def test_reload_swaps_thresholds(cfg: RouterConfig) -> None:
    vote = Vote("technical", 0.75, "medium", (), (("technical", 0.75),))
    rt = Router(cfg, None, _FixedVote(vote))
    assert rt.route("explain tls").level == "medium"
    data = _raw()
    data["escalate"]["technical_floor"] = 0.8  # type: ignore[index]
    rt.reload(RouterConfig.from_dict(data))
    assert rt.route("explain tls").level == "local"


# --- kNN tier ---------------------------------------------------------------------------------
def _nb(label: str, level: str) -> Neighbour:
    return Neighbour("ex", 0.9, label, level)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("label", "conf", "level", "ctx", "want", "rule"),
    [
        ("technical", 0.80, "medium", RouteContext(), "medium", "knn.escalate.technical"),
        ("planning", 0.72, "medium", RouteContext(), "medium", "knn.escalate.planning"),
        ("vision", 0.90, "small", RouteContext(), "small", "knn.escalate.vision"),
        ("technical", 0.64, "medium", RouteContext(), "local", "local_first.borderline.technical"),
        ("technical", 0.35, "large", RouteContext(), "local", "local_first.borderline.technical"),
        ("technical", 0.34, "large", RouteContext(), "local", "local_first.low.technical"),
        ("planning", 0.90, "local", RouteContext(), "local", "knn.level_local.planning"),
        ("technical", 0.90, None, RouteContext(), "medium", "knn.escalate.technical"),
        ("chat", 1.00, "local", RouteContext(), "local", "knn.local.chat"),
        ("safety", 1.00, "local", RouteContext(), "local", "knn.local.safety"),
        ("memory", 1.00, "local", RouteContext(mode="public"), "local", "privacy.public_memory"),
        (
            "technical",
            0.90,
            "large",
            RouteContext(usage="amber"),
            "medium",
            "knn.escalate.technical",
        ),
        ("technical", 0.90, "large", RouteContext(usage="red"), "local", "knn.escalate.technical"),
    ],
)
def test_knn_decision_rules(
    cfg: RouterConfig,
    label: str,
    conf: float,
    level: str | None,
    ctx: RouteContext,
    want: str,
    rule: str,
) -> None:
    vote = Vote(label, conf, level, (_nb(label, level or "local"),), ((label, conf),))  # type: ignore[arg-type]
    d = Router(cfg, None, _FixedVote(vote)).route("what is this", ctx)
    assert d.level == want
    assert d.rule_id == rule


def test_complexity_bumps_one_rung_and_never_past_large(cfg: RouterConfig) -> None:
    long_text = (
        "write a python script and design a plan, compare the tradeoffs and debug the error " * 3
    )
    assert r.complexity(long_text) >= cfg.complexity_step
    for voted, want in [("small", "medium"), ("medium", "large"), ("large", "large")]:
        vote = Vote("technical", 0.9, voted, (), ())  # type: ignore[arg-type]
        assert Router(cfg, None, _FixedVote(vote)).route(long_text).level == want


def test_usage_caps_explicit_only_at_red(cfg: RouterConfig) -> None:
    rt = Router(cfg)
    assert rt.route("use the large model", RouteContext(usage="amber")).level == "large"
    red = rt.route("use the large model", RouteContext(usage="red"))
    assert red.level == "local"
    assert red.caps == ("usage.red",)


def test_knn_unavailable_stays_local_and_never_fetches(cfg: RouterConfig, tmp_path: Path) -> None:
    class _Absent:
        name = "absent"

        def encode(self, texts: Sequence[str]) -> list[list[float]]:
            raise EmbedderUnavailableError(f"model files missing: {tmp_path / 'absent-model'}")

    knn = KnnTier(load_examples(EXAMPLES), _Absent(), k=cfg.k)
    d = Router(cfg, None, knn).route("explain how dns works")
    assert (d.tier, d.level, d.rule_id) == ("default", "local", "knn.unavailable")
    assert knn.unavailable is not None and "model files missing" in knn.unavailable


def test_knn_vote_is_deterministic_and_order_independent(cfg: RouterConfig) -> None:
    examples = load_examples(EXAMPLES)
    a = KnnTier(examples, HashingEmbedder(), k=cfg.k)
    shuffled = list(examples)
    random.Random(7).shuffle(shuffled)  # noqa: S311  (test data order, not crypto)
    b = KnnTier(shuffled, HashingEmbedder(), k=cfg.k)
    texts = [
        "write a python script to rename files",
        "plan a trip with a budget",
        "do you know any good riddles",
        "is the door open",
    ]
    for text in texts:
        va, vb = a.classify(text), b.classify(text)
        assert va == a.classify(text)
        assert va is not None and vb is not None
        assert (va.label, va.confidence, va.level, va.neighbours) == (
            vb.label,
            vb.confidence,
            vb.level,
            vb.neighbours,
        )


def test_knn_ties_break_by_example_id() -> None:
    same = [
        Example("b", "same text", "chat", "local"),
        Example("a", "same text", "technical", "medium"),
    ]
    v = KnnTier(same, HashingEmbedder(), k=1).classify("same text")
    assert v is not None and v.neighbours[0].example_id == "a"


def test_examples_cover_every_label_with_a_stable_vote() -> None:
    examples = load_examples(EXAMPLES)
    per: dict[str, int] = {}
    for e in examples:
        per[e.label] = per.get(e.label, 0) + 1
    assert set(per) == {"chat", "device", "memory", "vision", "planning", "technical", "safety"}
    assert min(per.values()) >= 8
    assert {e.level for e in examples} <= set(LEVELS)


def test_examples_reject_forbidden_levels(tmp_path: Path) -> None:
    p = tmp_path / "ex.jsonl"
    p.write_text(json.dumps({"id": "x", "text": "hi", "label": "chat", "level": "xlarge"}) + "\n")
    with pytest.raises(ValueError, match="level"):
        load_examples(p)


# --- xlarge / best never selected ----------------------------------------------------------------
def test_level_set_is_closed() -> None:
    assert LEVELS == ("local", "small", "medium", "large")


def test_no_route_selects_xlarge_or_best(cfg: RouterConfig) -> None:
    knn = KnnTier(load_examples(EXAMPLES), HashingEmbedder(), k=cfg.k)
    rt = Router(cfg, None, knn)
    cases = [
        json.loads(x)["text"] for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    rnd = random.Random(11)  # noqa: S311  (test data order, not crypto)
    words = ["xlarge", "best", "escalate", "this", "large", "work", "long", "use", "the", "model"]
    fuzz = [" ".join(rnd.choice(words) for _ in range(6)) for _ in range(200)]
    for text in cases + fuzz + ["ask xlarge", "use xlarge", "ask best", "use the best model"]:
        for usage in ("green", "amber", "red"):
            d = rt.route(text, RouteContext(usage=usage))  # type: ignore[arg-type]
            assert d.level is None or d.level in LEVELS
            assert d.level not in ("xlarge", "best")


# --- log record and /route ----------------------------------------------------------------------
REC_KEYS = {
    "ts", "route_id", "input_hash", "input_len", "tier", "rule_id", "rule_ref", "level",
    "features", "thresholds", "caps", "cascade", "outcome",
}  # fmt: skip


def test_log_record_shape_and_no_message_text(cfg: RouterConfig, tmp_path: Path) -> None:
    knn = KnnTier(load_examples(EXAMPLES), HashingEmbedder(), k=cfg.k)
    rt = Router(cfg, None, knn)
    log = RouteLog(tmp_path / "logs" / "router.jsonl", key=b"example-key-0123456")
    private_text = "write a rust function for the quartz ledger of example person"
    d = rt.route(private_text)
    rec = log.append(d, private_text, cfg)
    assert REC_KEYS <= set(rec)
    assert {"label", "confidence", "neighbours", "scores"} <= set(rec)
    assert len(rec["neighbours"]) == cfg.k  # type: ignore[arg-type]
    for n in rec["neighbours"]:  # type: ignore[union-attr]
        assert set(n) == {"id", "sim", "label"}  # type: ignore[arg-type]
    want = [0.75, cfg.line("escalate.technical_floor")]
    assert rec["thresholds"]["escalate.technical_floor"] == want  # type: ignore[index]
    line = (tmp_path / "logs" / "router.jsonl").read_text(encoding="utf-8")
    assert json.loads(line)["route_id"] == d.route_id
    for word in ("quartz", "ledger", "rust function"):
        assert word not in line
    assert (
        rec["input_hash"] != record(d, private_text, cfg, key=b"example-other-key-01")["input_hash"]
    )


def test_intent_slots_logged_by_name_only(cfg: RouterConfig) -> None:
    hit = IntentHit(
        "Remember",
        None,
        (("memory_fact", "the box is in the attic"),),
        complete=False,
        stub=True,
    )

    class _Intents:
        def match(self, text: str) -> IntentHit | None:
            return hit

    d = Router(cfg, _Intents(), None).route("remember that the box is in the attic")
    rec = record(d, "remember that the box is in the attic", cfg)
    assert rec["intent"]["slots"] == ["memory_fact"]  # type: ignore[index]
    assert "attic" not in json.dumps(rec)


def test_route_explanations(cfg: RouterConfig, tmp_path: Path) -> None:
    knn = KnnTier(load_examples(EXAMPLES), HashingEmbedder(), k=cfg.k)
    rt = Router(cfg, None, knn)
    log = RouteLog(tmp_path / "router.jsonl", key=b"example-key-0123456")
    assert log.explain_last() == "No routing decision yet."
    d = rt.route("escalate this about the invoice")
    log.append(d, "escalate this about the invoice", cfg)
    last = log.explain_last()
    assert d.route_id in last and "explicit.step_up" in last and "router.toml:" in last
    assert log.get(d.route_id) is log.get("last")
    dry = explain_dry(rt, "do you know any good riddles")
    assert dry.startswith("Dry run.") and "answered it myself" in dry
    assert (
        len((tmp_path / "router.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    )  # dry run not logged
    knn_rec = record(rt.route("write a python script to back up photos"), "x", cfg)
    assert "Nearest examples" in explain(knn_rec)
    texts = ("stop", "use the large model", "do you know any good riddles")
    s = stats([record(rt.route(t), t, cfg) for t in texts])
    assert s["tier"]["reflex"] == 1 and s["tier"]["explicit"] == 1


def test_router_cost_is_small(cfg: RouterConfig) -> None:
    import time

    knn = KnnTier(load_examples(EXAMPLES), HashingEmbedder(), k=cfg.k)
    rt = Router(cfg, None, knn)
    rt.route("warm up")
    times: list[float] = []
    for text in [
        "plan a three day trip with a budget",
        "do you know any good riddles",
        "write a sql query for duplicates",
    ] * 20:
        a = time.perf_counter()
        rt.route(text)
        times.append(time.perf_counter() - a)
    times.sort()
    assert times[int(len(times) * 0.95) - 1] < 0.020
