"""Router acceptance tests for the reflex tier, written from its spec only."""

# ruff: noqa: RUF001

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aibrain.mind import router
from aibrain.mind.router import (
    HELP_LINE,
    RESUME_PHRASES,
    STOP_PHRASES,
    Reflex,
    ReflexKind,
    match,
    match_stop_voice,
    normalise,
)

pytestmark = pytest.mark.unit

CH = "message"

SPEC_STOP = ["stop", "halt", "freeze", "stop it", "emergency stop", "robot stop", "robot, stop"]
SPEC_STOP_EMOJI = ["\U0001f6d1", "✋"]
SPEC_RESUME = ["resume", "continue", "go ahead"]
SPEC_HELP = ["help"]
SPEC_STATUS = ["status"]
SPEC_LOOK = ["photo", "look", "snap"]
SPEC_DOCK = ["dock", "go dock", "go home"]
# Commands whose ReflexKind member name the spec does not fix: only "is a Reflex" is asserted.
SPEC_OTHER = [
    "battery",
    "where are you",
    "come out",
    "public mode",
    "private mode",
    "/route",
]


def _variants(phrase: str) -> list[str]:
    """Case, extra-space and trailing-punctuation variants of one phrase."""
    out = [
        phrase,
        phrase.upper(),
        phrase.title(),
        "  " + phrase + "  ",
        phrase + "!",
        phrase + ".",
        phrase + "?!",
    ]
    if " " in phrase:
        out.append(phrase.replace(" ", "   "))
    return out


def _cases(phrases: list[str], kind: ReflexKind) -> list:
    return [pytest.param(v, kind, id=f"{kind.name}-{v!r}") for p in phrases for v in _variants(p)]


POSITIVE = (
    _cases(SPEC_STOP + SPEC_STOP_EMOJI, ReflexKind.STOP)
    + _cases(SPEC_RESUME, ReflexKind.RESUME)
    + _cases(SPEC_HELP, ReflexKind.HELP)
    + _cases(SPEC_STATUS, ReflexKind.STATUS)
    + _cases(SPEC_LOOK, ReflexKind.LOOK)
    + _cases(SPEC_DOCK, ReflexKind.DOCK)
)


@pytest.mark.parametrize(("text", "kind"), POSITIVE)
def test_positive_kind(text: str, kind: ReflexKind) -> None:
    r = match(text, CH)
    assert isinstance(r, Reflex)
    assert r.kind is kind


@pytest.mark.parametrize(
    "text", [pytest.param(t, id=repr(t)) for t in SPEC_STOP + SPEC_RESUME + SPEC_HELP]
)
def test_simple_positive_has_no_args(text: str) -> None:
    r = match(text, CH)
    assert r is not None
    assert r.args == ()


@pytest.mark.parametrize("text", [pytest.param(t + "️", id=repr(t)) for t in SPEC_STOP_EMOJI])
def test_emoji_variation_selector_stripped(text: str) -> None:
    assert match(text, CH) == Reflex(ReflexKind.STOP)


@pytest.mark.parametrize(
    "text",
    [pytest.param(v, id=repr(v)) for p in SPEC_OTHER for v in _variants(p)],
)
def test_other_commands_match(text: str) -> None:
    assert isinstance(match(text, CH), Reflex)


@pytest.mark.parametrize("channel", ["message", "voice", "slack", "test", ""])
def test_channel_passthrough_does_not_change_text_match(channel: str) -> None:
    assert match("stop", channel) == Reflex(ReflexKind.STOP)
    assert match("please stop", channel) == Reflex(ReflexKind.STOP)
    assert match("please do not stop", channel) is None


TURN_POS = [
    pytest.param(f"turn {_d} {_n}", _d, int(_n), id=f"turn-{_d}-{_n}")
    for _d in ("left", "right")
    for _n in ("1", "5", "45", "90", "180", "359", "360", "7")
]
for _d in ("left", "right"):
    TURN_POS.append(pytest.param(f"TURN {_d.upper()}  90.", _d, 90, id=f"turn-{_d}-upper-spaced"))
    TURN_POS.append(pytest.param(f"Turn {_d} 90!", _d, 90, id=f"turn-{_d}-bang"))


@pytest.mark.parametrize(("text", "direction", "n"), TURN_POS)
def test_turn_with_angle(text: str, direction: str, n: int) -> None:
    r = match(text, CH)
    assert r is not None
    assert r.kind is ReflexKind.TURN
    assert direction in r.args
    assert n in r.args


@pytest.mark.parametrize("direction", ["left", "right"])
def test_turn_without_angle(direction: str) -> None:
    r = match(f"turn {direction}", CH)
    assert r is not None
    assert r.kind is ReflexKind.TURN
    assert direction in r.args
    assert not any(isinstance(a, int) for a in r.args)


def test_turn_args_distinguish_direction_and_angle() -> None:
    assert match("turn left 90", CH) != match("turn right 90", CH)
    assert match("turn left 90", CH) != match("turn left 91", CH)


def test_help_line_is_nonempty_text() -> None:
    assert isinstance(HELP_LINE, str)
    assert HELP_LINE.strip() != ""


def test_spec_stop_phrases_subset() -> None:
    expected = {normalise(p) for p in SPEC_STOP + SPEC_STOP_EMOJI}
    assert expected <= {normalise(p) for p in STOP_PHRASES}
    assert set(SPEC_STOP + SPEC_STOP_EMOJI) <= set(STOP_PHRASES) or expected <= set(STOP_PHRASES)


def test_spec_resume_phrases_subset() -> None:
    assert set(SPEC_RESUME) <= set(RESUME_PHRASES)


def test_stop_and_resume_disjoint() -> None:
    assert not (set(STOP_PHRASES) & set(RESUME_PHRASES))


def test_constants_are_frozensets() -> None:
    assert isinstance(STOP_PHRASES, frozenset)
    assert isinstance(RESUME_PHRASES, frozenset)
    assert router.STOP_PHRASES is STOP_PHRASES


# ---------------------------------------------------------------- negatives

_NEG_BASE = SPEC_STOP + SPEC_RESUME + SPEC_HELP + SPEC_STATUS + SPEC_LOOK + SPEC_DOCK + SPEC_OTHER
_NEG_BASE_TEXT = [p for p in _NEG_BASE if p != "/route"]

NEGATIVES: list[str] = [
    # spec-named
    "please don't stop",
    "don't stop",
    "do not stop",
    "non-stop",
    "nonstop",
    "stop sign",
    "stop signs",
    "unstoppable",
    "stopwatch",
    "stop by the shop",
    "stop the music later",
    "stopping",
    "stopped",
    "stops",
    "I said stop",
    'he said "stop" to me',
    'the sign says "STOP" in red',
    "the word stop is short",
    "bus stop",
    "full stop",
    "stop and go",
    "halted",
    "frozen",
    "freezer",
    "helpful",
    "helpless",
    "helping",
    "statuses",
    "status quo",
    "battery low",
    "batteries",
    "photograph",
    "photos",
    "looking",
    "look at that",
    "snapshot",
    "snapping",
    "docking",
    "dock the boat",
    "go homework",
    "go home now please",
    "go ahead and stop",
    "continue reading",
    "continued",
    "resuming",
    "resume writing",
    # other languages
    "arrête",
    "para",
    "стоп",
    "停止",
    "止まれ",
    "halt!!! achtung",
    "alto ahora",
    "ayuda",
    "hilfe",
    "ストップ",
    # emoji, empty, whitespace
    "",
    " ",
    "   ",
    "\t",
    "\n",
    "\r\n",
    " ",
    "\U0001f600",
    "\U0001f44d",
    "\U0001f6d1\U0001f6d1",
    "\U0001f6d1 stop",
    "stop \U0001f6d1",
    "✋✋",
    "✋ hello",
    "\U0001f6d1✋",
    # zero-width characters alone (padded phrases are positives, see ZERO_WIDTH_POSITIVE)
    "​",
    "﻿",
    # homoglyph look-alikes (Cyrillic and Greek; NFKC does not equate these)
    "ѕtop",
    "stоp",
    "ѕtор",
    "hаlt",
    "frееze",
    "hеlp",
    "σtop",
    "stοp",
    "resυme",
    # long input
    "stop " * 2000,
    "a" * 10240,
    "stop" + " " * 10240 + "now",
    "x" * 10240 + " stop",
    "\n".join(["stop"] * 3),
    # TURN bounds
    "turn left 0",
    "turn right 0",
    "turn 0",
    "turn left 361",
    "turn right 361",
    "turn 361",
    "turn left 999",
    "turn left 1000",
    "turn left 36000",
    "turn left -5",
    "turn right -5",
    "turn -5",
    "turn left +5",
    "turn left 4.5",
    "turn right 4.5",
    "turn 4.5",
    "turn left 4,5",
    "turn left ninety",
    "turn right ninety",
    "turn ninety",
    "turn left 0090",
    "turn left 00090",
    "turn right 0360",
    "turn left 00000",
    "turn left 1e2",
    "turn left 0x5a",
    "turn left 9 0",
    "turn left ٩٠",
    "turn left ١",
    "turn up",
    "turn up 90",
    "turn left right",
    "turn left 90 degrees",
    "turn left 90 90",
    "turn lefty",
    "turn",
    "turn 90",
    "left 90",
    "turnleft 90",
]

# Families: every phrase wrapped in text that makes it a non-whole-message.
for _p in _NEG_BASE_TEXT:
    NEGATIVES.append("please " + _p)
    NEGATIVES.append("don't " + _p)
    NEGATIVES.append(_p + " please")
    NEGATIVES.append(_p + " and then dance")
    NEGATIVES.append("hey buddy " + _p + " now")
    NEGATIVES.append("not " + _p)
    NEGATIVES.append(_p + "x")
    NEGATIVES.append("x" + _p)
    NEGATIVES.append(_p[:-1])

# A core STOP word wrapped in "please" is a STOP (see test_polite_stop_forms_are_stop), so the
# family above keeps only what is still not a whole-message phrase.
NEGATIVES = [n for n in dict.fromkeys(NEGATIVES) if normalise(n) not in router.STOP_PHRASES]


def _neg_id(s: str) -> str:
    return repr(s if len(s) <= 40 else s[:37] + "...")


@pytest.mark.parametrize(
    "text",
    ["please stop", "stop please", "Stop now.", "stop right now", "hey robot, stop", "please halt"],
)
def test_polite_stop_forms_are_stop(text: str) -> None:
    assert match(text, CH) == Reflex(ReflexKind.STOP)
    assert match_stop_voice(text) is True


def test_negative_table_has_at_least_200_cases() -> None:
    assert len(NEGATIVES) >= 200


@pytest.mark.parametrize("text", [pytest.param(n, id=_neg_id(n)) for n in NEGATIVES])
def test_negative_gives_none(text: str) -> None:
    # Truncated phrases ("hel", "stop i") are not phrases either.
    assert match(text, CH) is None


# ---------------------------------------------------------------- stop voice

VOICE_POSITIVE = [
    "stop",
    "STOP",
    "Stop!",
    "  stop  ",
    "stop.",
    "stop it",
    "stop the car",
    "halt",
    "freeze",
    "emergency stop",
    "robot stop",
    "robot, stop",
    "\U0001f6d1",
    "✋",
]


@pytest.mark.parametrize("text", [pytest.param(t, id=repr(t)) for t in VOICE_POSITIVE[:8]])
def test_voice_token_stop_positive(text: str) -> None:
    assert match_stop_voice(text) is True


@pytest.mark.parametrize(
    "text", [pytest.param(t, id=repr(t)) for t in ("stop", "STOP", "stop!", " stop ")]
)
def test_voice_stop_alone_positive(text: str) -> None:
    assert match_stop_voice(text) is True


@pytest.mark.parametrize(
    "text", [pytest.param(t, id=repr(t)) for t in ("stop it", "stop the car", "stop now")]
)
def test_voice_first_word_of_short_utterance(text: str) -> None:
    assert match_stop_voice(text) is True


VOICE_NEGATIVE = [
    "",
    " ",
    "\n",
    "don't stop",
    "please don't stop",
    "do not stop",
    "non-stop",
    "nonstop",
    "unstoppable",
    "stopwatch",
    "stopping",
    "stopped",
    "stops",
    "stop the music later",
    "stop by the shop on the way",
    "I said stop",
    "bus stop",
    "full stop",
    "the sign says stop in red letters",
    "keep going",
    "go ahead",
    "resume",
    "status",
    "help",
    "arrête",
    "стоп",
    "停止",
    "\U0001f600",
    "​stop​​" + "x",
    "ѕtop",
    "stоp",
    "a" * 10240,
    "stop " * 2000,
    "x " * 5000 + "stop",
    "stop" + "x" * 10240,
]


@pytest.mark.parametrize("text", [pytest.param(n, id=_neg_id(n)) for n in VOICE_NEGATIVE])
def test_voice_negative_is_false(text: str) -> None:
    assert match_stop_voice(text) is False


def test_voice_four_word_utterance_starting_with_stop_is_false() -> None:
    assert match_stop_voice("stop the music later") is False
    assert match_stop_voice("stop that right now") is False


def test_voice_returns_bool() -> None:
    assert isinstance(match_stop_voice("stop"), bool)
    assert isinstance(match_stop_voice("hello"), bool)


# ------------------------------------------- rulings on punctuation, Cf and length

PUNCT_STOP = [
    "Robot. Stop.",
    "Robot: stop",
    '"Stop"',
    "...stop",
    "stop!!!",
    "✋\U0001f3fd",
]


@pytest.mark.parametrize("text", [pytest.param(t, id=repr(t)) for t in PUNCT_STOP])
def test_punctuation_anywhere_is_a_space_stop_positive(text: str) -> None:
    assert match(text, CH) == Reflex(ReflexKind.STOP)


ZERO_WIDTH_POSITIVE = [
    ("st​op", ReflexKind.STOP),
    ("s‍top", ReflexKind.STOP),
    ("​stop​", ReflexKind.STOP),
    ("stop​", ReflexKind.STOP),
    ("⁠stop", ReflexKind.STOP),
    ("ha‌lt", ReflexKind.STOP),
    ("he⁠lp", ReflexKind.HELP),
    ("﻿resume", ReflexKind.RESUME),
    ("✋\U0001f3fb", ReflexKind.STOP),
    ("✋\U0001f3ff", ReflexKind.STOP),
]


@pytest.mark.parametrize(
    ("text", "kind"), [pytest.param(t, k, id=repr(t)) for t, k in ZERO_WIDTH_POSITIVE]
)
def test_format_chars_and_skin_tones_are_stripped(text: str, kind: ReflexKind) -> None:
    r = match(text, CH)
    assert r is not None
    assert r.kind is kind


def test_zero_width_padded_stop_voice() -> None:
    assert match_stop_voice("st​op") is True


def test_route_keeps_leading_slash() -> None:
    assert isinstance(match("/route", CH), Reflex)
    assert isinstance(match("/route!", CH), Reflex)


SLASH_STOP = ["/stop", "/ stop", "/STOP!"]


@pytest.mark.parametrize("text", [pytest.param(t, id=repr(t)) for t in SLASH_STOP])
def test_slash_stop_fails_safe_to_stop(text: str) -> None:
    assert match(text, CH) == Reflex(ReflexKind.STOP)
    assert match_stop_voice(text) is True


def test_other_slash_forms_are_not_commands() -> None:
    for text in ("/status", "/dock", "/resume", "/help", "/turn left"):
        assert match(text, CH) is None


def test_over_256_chars_is_none_and_fast() -> None:
    import time

    inputs = ["ﷺ" * 10000, "a" * 257, "stop it " * 40, "a" * 300 + " stop"]
    for s in inputs:
        assert len(s) > 256
        assert match(s, CH) is None
    for s in inputs:
        t0 = time.perf_counter()
        for _ in range(100):
            match(s, CH)
        assert (time.perf_counter() - t0) / 100 <= 0.001


# ---------------------------------------------------------------- normalise


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("STOP", "stop"),
        ("  Stop  ", "stop"),
        ("stop!", "stop"),
        ("Go   Ahead.", "go ahead"),
        ("ｓｔｏｐ", "stop"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalise_values(raw: str, expected: str) -> None:
    assert normalise(raw) == expected


# ---------------------------------------------------------------- property


@settings(max_examples=300, deadline=None)
@given(st.text(max_size=200))
def test_match_never_raises_and_is_idempotent_under_normalise(text: str) -> None:
    r = match(text, CH)
    assert r is None or isinstance(r, Reflex)
    n = normalise(text)
    assert match(n, CH) == r
    assert normalise(n) == n


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=200))
def test_voice_never_raises_and_returns_bool(text: str) -> None:
    assert isinstance(match_stop_voice(text), bool)


@settings(max_examples=200, deadline=None)
@given(
    st.sampled_from(SPEC_STOP + SPEC_RESUME),
    st.text(alphabet="abcdefghij ", min_size=1, max_size=20),
)
def test_suffix_makes_it_not_a_whole_message(phrase: str, junk: str) -> None:
    word = junk.strip()
    if not word:
        return
    assert match(phrase + " " + word, CH) is None or normalise(phrase + " " + word) in (
        {normalise(p) for p in STOP_PHRASES} | {normalise(p) for p in RESUME_PHRASES}
    )
