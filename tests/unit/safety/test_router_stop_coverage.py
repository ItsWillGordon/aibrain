"""The router config loader's refusals and the STOP-with-override helper.

A broken config/router.toml is something a hand edit can really produce, so every case builds
its input as a toml document (the real file with one defect) and runs it through the same
`RouterConfig.load` / `from_dict` path the mind uses. A defect must raise ConfigError: the gate then
fails toward STOP (`is_stop` with no loadable config), it never loads a half-valid router.
"""

from __future__ import annotations

import copy
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aibrain.mind.router import (
    EMERGENCY_STOP_PHRASE,
    ROUTER_TOML,
    ConfigError,
    Reflex,
    ReflexKind,
    Router,
    RouterConfig,
    StopForm,
    _has_emergency,  # pyright: ignore[reportPrivateUsage]
    _is_conversation,  # pyright: ignore[reportPrivateUsage]
    _starts_emergency,  # pyright: ignore[reportPrivateUsage]
    _stop_words,  # pyright: ignore[reportPrivateUsage]
    _without_name,  # pyright: ignore[reportPrivateUsage]
    is_stop,
    match,
    match_stop_voice,
    normalise,
    stop_form,
    stop_then_override,
)

pytestmark = [pytest.mark.unit, pytest.mark.safety, pytest.mark.timeout(20)]

REAL = RouterConfig.load(ROUTER_TOML)


def _data() -> dict[str, Any]:
    with ROUTER_TOML.open("rb") as fh:
        return copy.deepcopy(tomllib.load(fh))


def test_the_real_file_loads() -> None:
    assert RouterConfig.from_dict(_data(), path=str(ROUTER_TOML)).explicit


def test_a_file_that_is_not_toml_is_a_config_error(tmp_path: Path) -> None:
    p = tmp_path / "router.toml"
    p.write_text("[bias\nkeep_from = ", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"router\.toml"):
        RouterConfig.load(p)


def test_a_multiline_array_in_the_file_keeps_line_numbers_of_later_keys(tmp_path: Path) -> None:
    text = ROUTER_TOML.read_text(encoding="utf-8")
    p = tmp_path / "router.toml"
    p.write_text(text + "\n[extra]\nitems = [\n  1,\n  2,\n]\nafter = 3\n", encoding="utf-8")
    cfg = RouterConfig.load(p)
    assert cfg.line("explicit.rules[0]") == REAL.line("explicit.rules[0]")
    assert cfg.line("extra.after") == len(p.read_text(encoding="utf-8").splitlines())
    assert cfg.line("extra.items") < cfg.line("extra.after")


def _bias_as_text(d: dict[str, Any]) -> None:
    d["local_first"]["keep_from"] = "low"


def _empty_embedder(d: dict[str, Any]) -> None:
    d["knn"]["embedder"] = ""


def _rules_missing(d: dict[str, Any]) -> None:
    d["explicit"]["rules"] = []


def _rule_not_a_table(d: dict[str, Any]) -> None:
    d["explicit"]["rules"] = [1]


def _rule_without_id(d: dict[str, Any]) -> None:
    d["explicit"]["rules"][0].pop("id")


def _lead_not_a_string(d: dict[str, Any]) -> None:
    d["explicit"]["rules"][0]["only_after"] = 5


def _bad_pattern(d: dict[str, Any]) -> None:
    d["explicit"]["rules"][0]["pattern"] = "(unclosed"


def _bad_lead(d: dict[str, Any]) -> None:
    d["explicit"]["rules"][3]["only_after"] = "[unclosed"


def _k_zero(d: dict[str, Any]) -> None:
    d["knn"]["k"] = 0


def _fallback_level_local(d: dict[str, Any]) -> None:
    d["escalate"]["fallback_level"] = "local"


def _forbidden_level(d: dict[str, Any]) -> None:
    d["escalate"]["fallback_level"] = "xlarge"


def _band_inverted(d: dict[str, Any]) -> None:
    d["local_first"]["keep_from"] = 0.9
    d["local_first"]["keep_below"] = 0.1


@pytest.mark.parametrize(
    "mutate",
    [
        _bias_as_text,
        _empty_embedder,
        _rules_missing,
        _rule_not_a_table,
        _rule_without_id,
        _lead_not_a_string,
        _bad_pattern,
        _bad_lead,
        _k_zero,
        _fallback_level_local,
        _forbidden_level,
        _band_inverted,
    ],
)
def test_a_defective_config_is_refused(mutate: Callable[[dict[str, Any]], None]) -> None:
    d = _data()
    mutate(d)
    with pytest.raises(ConfigError):
        RouterConfig.from_dict(d, path=str(ROUTER_TOML))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("stop escalate this", True),
        ("escalate this stop", True),
        ("stop, work closely", True),
        ("escalate this", False),
        ("stop by the shop", False),
    ],
)
def test_stop_then_override_agrees_with_the_one_matcher(text: str, expected: bool) -> None:
    assert stop_then_override(text, REAL) is expected
    if expected:
        assert is_stop(text, REAL)


@pytest.mark.parametrize(
    "text",
    [
        "emergency stop",
        "robot emergency stop",
        "emergency stop robot",
        "Robot, emergency stop, Robot",
    ],
)
def test_every_name_wrapped_emergency_stop_is_emergency(text: str) -> None:
    assert stop_form(text, REAL) is StopForm.EMERGENCY
    assert stop_form(text) is StopForm.EMERGENCY


# `stop_form` lost its last arm `_without_name(normalise(text)) ==
# EMERGENCY_STOP_PHRASE -> EMERGENCY`. The oracle below is the old function, verbatim; the new one
# must agree with it on every phrasing (case, punctuation, unicode spaces and zero-widths,
# full-width letters, "robot" before/after/twice, a leading "/", words before and after).
def _old_stop_form(text: str, cfg: RouterConfig | None) -> StopForm | None:
    if _starts_emergency(normalise(text)):
        return StopForm.EMERGENCY
    if is_stop(text, cfg):
        return StopForm.EMERGENCY if _has_emergency(_stop_words(text).split(" ")) else StopForm.STOP
    if _without_name(normalise(text)) == EMERGENCY_STOP_PHRASE:
        return StopForm.EMERGENCY
    if _is_conversation(text):
        return StopForm.CONVERSATION
    return None


_NBSP, _EMSP, _ZW = chr(0xA0), chr(0x2003), chr(0x200B)  # no-break, em space, zero-width


def _wide(s: str) -> str:
    """Full-width letters (NFKC folds them back)."""
    return "".join(chr(ord(c) + 0xFEE0) for c in s)


_NAMES = ("", "robot", "Robot", "ROBOT", _wide("Robot"), "robot robot")
_CORES = (
    "emergency stop",
    "EMERGENCY STOP",
    "Emergency Stop",
    "emergency-stop",
    "emergency" + _NBSP + "stop",
    "emergency" + _EMSP + "stop",
    "emergency" + _ZW + "stop",
    "emer" + _ZW + "gency stop",
    _wide("emergency") + " stop",
    "emergency  stop",
    "emergency, stop",
    "emergencystop",
    "stop emergency",
    "emergency",
    "stop",
    "quiet",
    "be quiet",
    "stop escalate this",
)
_SEPS = (" ", ", ", "! ", _NBSP, "\t", "\n", "... ", " - ", _ZW)
_TRAILS = ("", "robot", "ROBOT")
_TAILS = ("", "now", "!!", "\U0001f6d1")


def _table() -> list[str]:
    out: list[str] = []
    for lead in _NAMES:
        for core in _CORES:
            for sep in _SEPS:
                for trail in _TRAILS:
                    for tail in _TAILS:
                        parts = [p for p in (lead, core, trail, tail) if p]
                        out.append(sep.join(parts))
                        out.append("/" + sep.join(parts))
    return out


def test_the_removed_emergency_arm_was_dead_on_a_large_table() -> None:
    table = _table()
    assert len(table) > 20000
    for text in table:
        if _without_name(normalise(text)) == EMERGENCY_STOP_PHRASE:
            assert _starts_emergency(normalise(text)), text  # the first arm already returned
        assert stop_form(text, REAL) is _old_stop_form(text, REAL), text


_WORDS = st.sampled_from(
    ["emergency", "stop", "robot", "Robot", "EMERGENCY", "STOP", "now", "quiet", "escalate", "this"]
)
_GLUE = st.sampled_from([" ", ",", "!", ".", _NBSP, _EMSP, _ZW, "\t", "-", "/", "?"])


@settings(max_examples=1500, deadline=None)
@given(st.lists(st.tuples(_GLUE, _WORDS), max_size=6), _GLUE, st.text(max_size=12))
def test_the_removed_emergency_arm_was_dead_for_any_phrasing(
    pieces: list[tuple[str, str]], end: str, noise: str
) -> None:
    text = "".join(g + w for g, w in pieces) + end
    for t in (text, text + noise, noise + text, noise):
        assert stop_form(t, REAL) is _old_stop_form(t, REAL), t
        assert stop_form(t) is _old_stop_form(t, None), t


# ---- polite and addressed STOP forms, and STOP followed by a lot of punctuation ----

_POLITE_STOPS = (
    "please stop",
    "stop now",
    "stop please",
    "hey robot stop",
    "robot please stop",
    "Hey Robot, STOP!",
    "ok robot, stop now",
    "please halt",
    "freeze now",
)


@pytest.mark.parametrize("text", _POLITE_STOPS)
def test_polite_and_addressed_stop_forms_are_stop(text: str) -> None:
    assert match(text, "message") == Reflex(ReflexKind.STOP)
    assert is_stop(text, REAL) and is_stop(text)
    assert match_stop_voice(text)
    assert stop_form(text, REAL) is StopForm.STOP
    assert Router(REAL).route(text).tier == "reflex"


@pytest.mark.parametrize("n", [1, 50, 252, 253, 300, 5000])
@pytest.mark.parametrize("mark", ["!", "?!", ". ", "\uff01"])
def test_stop_followed_by_any_amount_of_punctuation_is_stop(n: int, mark: str) -> None:
    text = "stop" + mark * n
    assert match(text, "message") == Reflex(ReflexKind.STOP)
    assert is_stop(text, REAL)
    assert match_stop_voice(text)


def test_punctuation_before_a_stop_past_the_cap_is_trimmed_too() -> None:
    assert match("!" * 400 + " stop " + "!" * 400, "message") == Reflex(ReflexKind.STOP)


@pytest.mark.parametrize(
    "text",
    [
        "don't stop",
        "do not stop",
        "never stop",
        "dont stop",
        "please don't stop",
        "do not stop now",
        "never stop please",
        "don't stop" + "!" * 300,
        "stop" + "a" * 300,
        "a" * 300 + " stop",
    ],
)
def test_negated_and_buried_stops_are_not_stop(text: str) -> None:
    assert match(text, "message") is None
    assert not is_stop(text, REAL)
    assert not match_stop_voice(text)
