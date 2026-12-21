"""Reflex tier: whole-message matching, normalisation and its work bounds."""

from typing import Literal

import pytest

from aibrain.mind import router as r
from aibrain.mind.router import Reflex, ReflexKind, match, match_stop_voice, normalise

pytestmark = pytest.mark.unit

STOP = [
    "stop",
    "halt",
    "freeze",
    "stop it",
    "emergency stop",
    "robot stop",
    "robot, stop",
    "\U0001f6d1",
    "✋",
]
RESUME = ["resume", "continue", "go ahead"]
SIMPLE = {
    "help": ReflexKind.HELP,
    "status": ReflexKind.STATUS,
    "battery": ReflexKind.BATTERY,
    "where are you": ReflexKind.WHERE,
    "photo": ReflexKind.LOOK,
    "look": ReflexKind.LOOK,
    "snap": ReflexKind.LOOK,
    "dock": ReflexKind.DOCK,
    "go dock": ReflexKind.DOCK,
    "go home": ReflexKind.DOCK,
    "come out": ReflexKind.COME_OUT,
    "public mode": ReflexKind.PUBLIC_MODE,
    "private mode": ReflexKind.PRIVATE_MODE,
    "/route": ReflexKind.ROUTE,
}


@pytest.mark.parametrize("p", STOP)
def test_stop_phrases(p: str) -> None:
    assert match(p, "message") == Reflex(ReflexKind.STOP)
    assert normalise(p) in r.STOP_PHRASES  # "robot, stop" reaches STOP as "robot stop"


def test_every_stop_phrase_is_a_fixed_point_of_normalise() -> None:
    assert {p for p in r.STOP_PHRASES if normalise(p) != p} == set()


@pytest.mark.parametrize("p", RESUME)
def test_resume_phrases(p: str) -> None:
    assert match(p, "message") == Reflex(ReflexKind.RESUME)
    assert p in r.RESUME_PHRASES


@pytest.mark.parametrize(("p", "kind"), list(SIMPLE.items()))
def test_simple_commands(p: str, kind: ReflexKind) -> None:
    assert match(p, "message") == Reflex(kind)


@pytest.mark.parametrize(
    "v",
    [
        "STOP",
        "  Stop  ",
        "stop!",
        "Stop!!!",
        "stop...",
        "stop?",
        "STOP" + chr(0xA0) + "IT",
        "stop   it",
        "✋️",
        "".join(chr(c) for c in (0xFF53, 0xFF54, 0xFF4F, 0xFF50)),  # fullwidth "stop"
    ],
)
def test_variants_stop(v: str) -> None:
    assert match(v, "message") == Reflex(ReflexKind.STOP)


def test_variants_other() -> None:
    assert match("  Where   ARE you?! ", "x") == Reflex(ReflexKind.WHERE)
    assert match("Go Home.", "x") == Reflex(ReflexKind.DOCK)
    assert match("ROBOT, STOP!", "x") == Reflex(ReflexKind.STOP)


@pytest.mark.parametrize(
    "t",
    [
        "don't stop",
        "stop the music later",
        "non-stop",
        "stopping",
        "",
        "   ",
        "!!!",
        "stop stop",
        "hello",
        "dock now",
        "status please",
    ],
)
def test_no_substring_hits(t: str) -> None:
    assert match(t, "message") is None


def test_turn_forms() -> None:
    assert match("turn left", "c") == Reflex(ReflexKind.TURN, ("left",))
    assert match("Turn Right", "c") == Reflex(ReflexKind.TURN, ("right",))
    assert match("turn left 90", "c") == Reflex(ReflexKind.TURN, ("left", 90))
    assert match("turn right 360!", "c") == Reflex(ReflexKind.TURN, ("right", 360))
    assert match("turn left 1", "c") == Reflex(ReflexKind.TURN, ("left", 1))
    assert match("turn left 090", "c") == Reflex(ReflexKind.TURN, ("left", 90))


@pytest.mark.parametrize(
    "t",
    [
        "turn left 0",
        "turn left 361",
        "turn left -5",
        "turn left +5",
        "turn left 1.5",
        "turn left ten",
        "turn up",
        "turn",
        "turn left 5 6",
        "spin left 5",
        "turn left 99999",
        "turn right 0360",
        "turn left 0090",
        "turn left 00090",
        "turn 90",
    ],
)
def test_turn_rejects(t: str) -> None:
    assert match(t, "c") is None


def test_channel_passthrough() -> None:
    for ch in ("message", "voice", "", "slack"):
        assert match("stop", ch) == Reflex(ReflexKind.STOP)
        assert match("hello", ch) is None


@pytest.mark.parametrize(
    "v",
    [
        "Robot. Stop.",
        "Robot: stop",
        '"Stop"',
        "...stop",
        "stop!!!",
        "(stop)",
        "stop" + chr(0x200B),
        chr(0x200B) + "stop" + chr(0x200B),
        "st" + chr(0x200D) + "op",
        chr(0x270B) + chr(0x1F3FD),
        chr(0x270B) + chr(0x1F3FB) + chr(0xFE0F),
    ],
)
def test_round2_stop_variants(v: str) -> None:
    assert match(v, "message") == Reflex(ReflexKind.STOP)


def test_round2_slash_and_punctuation() -> None:
    assert match("/route", "c") == Reflex(ReflexKind.ROUTE)
    assert match("  /Route! ", "c") == Reflex(ReflexKind.ROUTE)
    assert match("route", "c") is None
    assert match("a/route", "c") is None
    assert match("don't stop", "c") is None
    assert match("go-home", "c") == Reflex(ReflexKind.DOCK)
    assert match("turn, left; 90.", "c") == Reflex(ReflexKind.TURN, ("left", 90))


def test_round2_length_cap() -> None:
    assert normalise("a" * 257) == ""
    assert match("stop" + " " * 300, "c") == Reflex(ReflexKind.STOP)  # edges are trimmed first
    assert match("stop" + "a" * 300, "c") is None
    assert match(" " * 252 + "stop", "c") == Reflex(ReflexKind.STOP)  # exactly 256
    assert match_stop_voice("stop " * 100) is False


def _spy_unicodedata(monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    """Count the work the real normaliser hands to unicodedata (a work bound, not wall time)."""
    import unicodedata

    norm_in: list[int] = []
    cats = [0]
    real_normalize, real_category = unicodedata.normalize, unicodedata.category

    def spy_normalize(form: Literal["NFC", "NFD", "NFKC", "NFKD"], s: str) -> str:
        norm_in.append(len(s))
        return real_normalize(form, s)

    def spy_category(ch: str) -> str:
        cats[0] += 1
        return real_category(ch)

    monkeypatch.setattr(unicodedata, "normalize", spy_normalize)
    monkeypatch.setattr(unicodedata, "category", spy_category)
    return norm_in, cats


def test_round2_worst_case_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Was a 1 ms/call wall-clock bound (it flaked under load): now the work done per call.
    norm_in, cats = _spy_unicodedata(monkeypatch)
    big = chr(0xFDFA) * 10000
    for _ in range(10000):
        match(big, "c")
    # over the raw cap: no NFKC and no per-character work in any of the 10000 calls
    assert norm_in == [] and cats[0] == 0
    edge = "stop! " * 42  # 252 chars of punctuation-heavy input
    for _ in range(1000):
        match(edge, "c")
    # NFKC once per call over exactly the raw text; at most 256 category lookups per call
    assert norm_in == [len(edge)] * 1000
    assert cats[0] <= 1000 * 256


def test_slash_stop_fails_safe_to_stop() -> None:
    for v in ("/stop", "/ stop", "/STOP!", "  / Stop ", "/halt", "/emergency stop"):
        assert match(v, "message") == Reflex(ReflexKind.STOP), v
        assert match_stop_voice(v) is True, v
    for v in ("/status", "/dock", "/resume", "/help", "/turn left", "/stop later", "/route x"):
        assert match(v, "message") is None, v  # no other slash form becomes a command
    assert normalise("/stop") == "stop" and normalise("/ Route") == "/route"


def test_post_nfkc_cap_bounds_work_at_the_raw_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import unicodedata

    # A work bound, not a wall-clock one (the 1 ms/char timing failed under load): count the
    # characters the real code hands to unicodedata and bound them by the caps.
    norm_in: list[int] = []
    cats = [0]
    real_normalize, real_category = unicodedata.normalize, unicodedata.category

    def spy_normalize(form: Literal["NFC", "NFD", "NFKC", "NFKD"], s: str) -> str:
        norm_in.append(len(s))
        return real_normalize(form, s)

    def spy_category(ch: str) -> str:
        cats[0] += 1
        return real_category(ch)

    monkeypatch.setattr(unicodedata, "normalize", spy_normalize)
    monkeypatch.setattr(unicodedata, "category", spy_category)

    lig = chr(0xFDFA)  # NFKC expands this one code point to 18 characters
    assert normalise(lig * 256) == "" and match(lig * 256, "c") is None
    assert match_stop_voice(lig * 256) is False
    exact = lig * 14 + "stop"  # 18 raw chars, exactly 256 after NFKC: still normalised
    assert len(unicodedata.normalize("NFKC", exact)) == 256
    assert normalise(exact).endswith("stop") and normalise(exact + "s") == ""  # 257 -> ""
    worst = [
        lig * 256,
        "a" * 255 + lig,
        exact,
        "-" * 256,
        "-1" * 128,
        chr(0x200B) * 256,
        "stop! " * 42 + "stop",
    ]
    for text in worst:
        assert len(text) <= 256
        norm_in.clear()
        cats[0] = 0
        match(text, "c")
        match_stop_voice(text)  # two normalise calls on the same text
        # NFKC sees at most the raw cap, once per call; the per-character loop runs only over a
        # string already capped at 256 after NFKC, so at most 256 category lookups per call
        assert norm_in == [len(text)] * 2, repr(text[:4])
        assert cats[0] <= 2 * 256, (repr(text[:4]), cats[0])
    # input over the raw cap does no NFKC and no per-character work at all, however long
    for big in ("a" * 257, lig * 257, lig * 10000, "a" * 100000):
        norm_in.clear()
        cats[0] = 0
        assert match(big, "c") is None and match_stop_voice(big) is False
        assert norm_in == [] and cats[0] == 0, repr(big[:4])


def test_normalise() -> None:
    assert normalise("  HeLLo \t World!! ") == "hello world"
    assert normalise("✋️") == "✋"
    assert normalise("") == ""
    assert normalise("?!") == ""
    assert normalise("ﬁ") == "fi"


@pytest.mark.parametrize(
    "u",
    [
        "stop",
        "Stop!",
        "halt",
        "freeze",
        "emergency stop",
        "robot stop",
        "stop it",
    ],
)
def test_voice_stop_true(u: str) -> None:
    assert match_stop_voice(u) is True


@pytest.mark.parametrize(
    "u",
    [
        "don't stop",
        "non-stop",
        "stop the music later",
        "keep going",
        "",
        "do not stop now",
        "stopwatch",
    ],
)
def test_voice_stop_false(u: str) -> None:
    assert match_stop_voice(u) is False


def test_help_line_and_frozen() -> None:
    assert "stop" in r.HELP_LINE
    with pytest.raises(AttributeError):
        Reflex(ReflexKind.STOP).kind = ReflexKind.HELP  # type: ignore[misc]
    assert isinstance(r.STOP_PHRASES, frozenset)


def test_timing_mean_under_1ms(monkeypatch: pytest.MonkeyPatch) -> None:
    # Work bound instead of a 1 ms wall-clock mean: per call, one NFKC over the raw text and at
    # most one category lookup per character.
    norm_in, cats = _spy_unicodedata(monkeypatch)
    samples = [
        "stop",
        "turn left 90",
        "don't stop at all today",
        "hello there general",
        "\U0001f6d1",
    ]
    for i in range(1000):
        match(samples[i % 5], "message")
    assert norm_in == [len(samples[i % 5]) for i in range(1000)]
    assert cats[0] <= sum(len(samples[i % 5]) for i in range(1000))
