"""Mutation-test survivors of mind/router.py: a signed turn amount stays rejected."""

import pytest

from aibrain.mind.router import Reflex, ReflexKind, match, normalise

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("tail", "expected"),
    [(" ", "turn left -5"), ("!", "turn left -5"), (".", "turn left -5"), (" x", "turn left -5 x")],
)
def test_a_minus_glued_to_a_single_digit_survives_normalise_whatever_follows(
    tail: str, expected: str
) -> None:
    # mutant: the lookahead window widened to two characters ("5 " is not all digits), which turned
    # the "-" into a space and made "turn left -5 " a valid turn of 5 degrees
    assert normalise("turn left -5" + tail) == expected


@pytest.mark.parametrize("tail", [" ", "!", ".", "?"])
def test_a_signed_turn_amount_is_rejected_with_trailing_text(tail: str) -> None:
    assert match("turn left -5" + tail, "text") is None
    assert match("turn right -90" + tail, "text") is None


def test_an_unsigned_turn_amount_with_trailing_punctuation_still_matches() -> None:
    assert match("turn left 5 ", "text") == Reflex(ReflexKind.TURN, ("left", 5))
    assert match("turn right 90!", "text") == Reflex(ReflexKind.TURN, ("right", 90))
