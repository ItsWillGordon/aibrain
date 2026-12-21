"""One STOP matcher: `router.is_stop` and `Router.route` tier 1 always agree.

A STOP phrase joined to explicit override words ("stop escalate this", "escalate this, stop!")
must be a STOP, never an escalation, and the function a message gate calls (`is_stop`) must say
the same as the router for any text. The private project also runs these inputs through its
message gate; the gate is not published, so this file checks the router side and the shared matcher.
"""

from __future__ import annotations

import dataclasses
import re

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aibrain.mind import router
from aibrain.mind.router import (
    ROUTER_TOML,
    STOP_PHRASES,
    ExplicitRule,
    ReflexKind,
    Router,
    RouterConfig,
    is_stop,
)

pytestmark = pytest.mark.unit

CFG = RouterConfig.load(ROUTER_TOML)
OVERRIDES = (
    "escalate this",
    "use the small model",
    "use the medium model",
    "use the large model",
    "work closely",
    "work thoroughly",
    "work slowly",
    "work on this really thoroughly",
    "give it everything",
    "long form",
    "longform",
)
SEPS = (" ", ", ", "! ", ". ", " - ", "... ", ": ", "; ", "!!! ", " \u2014 ")
JOINED_PHRASES = (
    "stop escalate this",
    "stop, escalate this",
    "Stop. Escalate this what went wrong",
    "halt, work closely",
    "freeze! give it everything",
    "robot stop, use the large model",
    "emergency stop - long form",
    "stop, don't escalate this",
    "escalate this, stop!",
    "\U0001f6d1 escalate this",
    "/stop escalate this",
)


def _router_stop(text: str) -> bool:
    d = Router(CFG).route(text)
    return d.reflex is not None and d.reflex.kind is ReflexKind.STOP


def _case(s: str, how: int) -> str:
    return (s, s.upper(), s.title(), s.capitalize())[how]


@st.composite
def stop_forms(draw: st.DrawFn) -> str:
    head = _case(draw(st.sampled_from(sorted(STOP_PHRASES))), draw(st.integers(0, 3)))
    ov = _case(draw(st.sampled_from(OVERRIDES)), draw(st.integers(0, 3)))
    sep = draw(st.sampled_from(SEPS))
    lead = draw(st.sampled_from(("", "/", "  ")))
    if draw(st.booleans()):
        tail = draw(st.sampled_from(("", " now", " about the weather", "?", " please")))
        return f"{lead}{head}{sep}{ov}{tail}"
    end = draw(st.sampled_from(("", "!", ".", "!!")))
    return f"{lead}{ov}{sep}{head}{end}"


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(stop_forms())
def test_every_generated_stop_form_is_stop_on_both_paths(text: str) -> None:
    assert _router_stop(text), text
    assert is_stop(text, CFG), text


_WORDS = (
    "stop", "halt", "freeze", "it", "robot", "emergency", "escalate", "this", "large", "work",
    "closely", "model", "use", "small", "don't", "by", "the", "shop", "non-stop", "please",
    "\U0001f6d1", "\u270b", "and", "drive", "forward", "status", "dock", ",", "!", "/",
)  # fmt: skip


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.sampled_from(_WORDS), min_size=1, max_size=7))
def test_router_and_matcher_agree_on_any_text(words: list[str]) -> None:
    text = " ".join(words)
    assert _router_stop(text) == is_stop(text, CFG), text


@pytest.mark.parametrize("text", JOINED_PHRASES)
def test_a_stop_joined_to_override_words_is_stop(text: str) -> None:
    assert is_stop(text, CFG)
    d = Router(CFG).route(text)
    assert (d.tier, d.rule_id, d.level) == ("reflex", "reflex.stop", None)


@pytest.mark.parametrize(
    "text",
    ("don't stop", "unstoppable", "stop by the shop", "non-stop", "escalate this about stop signs"),
)
def test_ordinary_text_is_not_stop_on_either_path(text: str) -> None:
    assert not is_stop(text, CFG)
    assert not _router_stop(text)


def test_the_matcher_follows_a_reloaded_router_config() -> None:
    mind_router = Router(CFG)
    extra = ExplicitRule("oracle", re.compile(r"\bask the oracle\b"), "large", 0)
    mind_router.reload(dataclasses.replace(CFG, explicit=(*CFG.explicit, extra)))
    assert mind_router.route("stop, ask the oracle").rule_id == "reflex.stop"
    assert is_stop("stop, ask the oracle", mind_router.cfg)


def test_without_a_loadable_router_config_a_stop_head_with_more_words_is_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> Router:
        raise router.ConfigError("example-broken")

    monkeypatch.setattr(router, "default_router", broken)
    assert is_stop("stop, ask the oracle")
    assert is_stop("stop")
    assert not is_stop("don't stop")
