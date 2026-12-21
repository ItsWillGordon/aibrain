"""Router: decides, without a model, what handles a message.

Reflex tier: deterministic, no I/O, no model. Text channels need a whole-message match
after normalisation. Substring hits never count ("don't stop" is not STOP).

Tier chain (`Router.route`): STOP -> explicit override (100 % recall) -> other reflexes ->
intent sentences -> nearest-neighbour vote -> local. Thresholds and rules come from
config/router.toml (`RouterConfig.load`); every decision carries the rule id and the toml line it
used. This module never imports an intent matcher or an embedding model: those tiers plug in
through the `IntentTier` and `NeighbourTier` protocols, so the message gate keeps a light import.
Levels are local|small|medium|large only: no route can select any other model name.

The published tree has no intent matcher and no embedder; the tests plug fakes into both
protocols. The tier named "intents" is the intent-sentence tier.
"""

from __future__ import annotations

import enum
import itertools
import os
import re
import tomllib
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

__all__ = [
    "CONVERSATION_STOP_PHRASES",
    "EMERGENCY_STOP_PHRASE",
    "HELP_LINE",
    "LEVELS",
    "RESUME_PHRASES",
    "STOP_PHRASES",
    "ConfigError",
    "IntentHit",
    "IntentTier",
    "Level",
    "NeighbourTier",
    "Override",
    "Reflex",
    "ReflexKind",
    "RouteContext",
    "RouteDecision",
    "Router",
    "RouterConfig",
    "StopForm",
    "Vote",
    "complexity",
    "default_router",
    "match",
    "match_explicit",
    "match_override",
    "match_stop_voice",
    "normalise",
    "normalise_free",
    "route",
    "stop_form",
    "voice_stop_form",
]


class ReflexKind(enum.Enum):
    STOP = "stop"
    RESUME = "resume"
    HELP = "help"
    STATUS = "status"
    BATTERY = "battery"
    WHERE = "where"
    LOOK = "look"
    DOCK = "dock"
    TURN = "turn"
    COME_OUT = "come_out"
    # Named, with no executor behind them yet: they only get one fixed "not yet" line, from
    # every origin, and move nothing.
    COME_HERE = "come_here"
    LOOK_AT_ME = "look_at_me"
    BACK_UP = "back_up"
    PUBLIC_MODE = "public_mode"
    PRIVATE_MODE = "private_mode"
    ROUTE = "route"


@dataclass(frozen=True)
class Reflex:
    kind: ReflexKind
    args: tuple[int | str, ...] = ()


# The name the robot answers to in text and speech. One lower-case word.
ROBOT_NAME = "robot"

# A STOP is one of the core words, alone or wrapped in the few polite or addressing words
# people put around it ("please stop", "stop now", "hey robot stop"). It is still a
# whole-message match: "don't stop" and "never stop" are not in the set.
# Stop-sign (U+1F6D1) and raised hand (U+270B) are kept as characters.
_STOP_CORE: tuple[str, ...] = ("stop", "halt", "freeze", "stop it", "emergency stop")
_STOP_BEFORE: tuple[str, ...] = (
    "",
    "please",
    ROBOT_NAME,
    f"hey {ROBOT_NAME}",
    f"ok {ROBOT_NAME}",
    f"okay {ROBOT_NAME}",
    f"{ROBOT_NAME} please",
    f"hey {ROBOT_NAME} please",
)
_STOP_AFTER: tuple[str, ...] = ("", "now", "please", "right now", "now please", ROBOT_NAME)
STOP_PHRASES: frozenset[str] = frozenset(
    {
        " ".join(part for part in (before, core, after) if part)
        for before in _STOP_BEFORE
        for core in _STOP_CORE
        for after in _STOP_AFTER
    }
    | {"\U0001f6d1", "\u270b"}
)
RESUME_PHRASES: frozenset[str] = frozenset({"resume", "continue", "go ahead"})
HELP_LINE: str = (
    "I understand: stop, resume, status, battery, where are you, photo, "
    "dock, turn left|right [degrees], come out, public mode, private mode, help."
)

_MAX_RAW = 256
# Cap after NFKC+casefold too: U+FDFA expands 18x, so 256 raw chars could feed ~4600 chars
# to the per-character loop (> 1 ms). No reflex phrase comes near 256 characters.
_MAX_NORM = 256
# Punctuation and white space trimmed from both ends BEFORE the length cap, so "stop" followed
# by any amount of "!" is still the message "stop". A leading "/" is not trimmed (it marks a
# slash command). Trimming is one C-level strip over at most _MAX_FREE characters.
_EDGE_TRIM = (
    " \t\r\n\f\v!\"#$%&'()*+,-.:;<=>?@[\\]^_`{|}~"
    "\u00a1\u00bf\u2026\u203c\u2049\uff01\uff1f\u3002\uff0e"
)
# Variation selectors and emoji skin-tone modifiers (U+1F3FB-1F3FF).
_DROPPED: dict[int, None] = dict.fromkeys([0xFE0E, 0xFE0F, *range(0x1F3FB, 0x1F400)])
_TURN_MIN = 1
_TURN_MAX = 360

_TURN_AROUND: frozenset[str] = frozenset({"turn around", "turn round", "about face"})
_TURN_AROUND_DEG = 180

_SIMPLE: dict[str, ReflexKind] = {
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
    "come here": ReflexKind.COME_HERE,
    "look at me": ReflexKind.LOOK_AT_ME,
    "back up": ReflexKind.BACK_UP,
    "public mode": ReflexKind.PUBLIC_MODE,
    "private mode": ReflexKind.PRIVATE_MODE,
    "/route": ReflexKind.ROUTE,
}


def normalise(text: str) -> str:
    """Bounded, fail-safe normalisation for whole-message matching.

    Input over 256 characters first loses the punctuation and white space at its two ends
    ("stop" followed by 300 exclamation marks is still "stop"). What is still over 256, or over
    256 after NFKC and casefold, gives "" (no match; this also bounds match_stop_voice).
    Otherwise: NFKC, casefold,
    drop variation selectors, skin-tone modifiers and Cf (format/zero-width)
    characters, turn every punctuation character into a space, collapse
    whitespace and trim. One leading "/" is kept so "/route" still matches, except before a
    STOP phrase ("/stop" normalises to "stop").
    """
    if len(text) > _MAX_RAW:
        text = text[:_MAX_FREE].strip(_EDGE_TRIM)
        if len(text) > _MAX_RAW:
            return ""
    s = unicodedata.normalize("NFKC", text).casefold()
    if len(s) > _MAX_NORM:
        return ""
    s = s.translate(_DROPPED).lstrip()
    lead = s.startswith("/")
    if lead:
        s = s[1:]
    out: list[str] = []
    for i, ch in enumerate(s):
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        # A sign glued to a digit ("-5") stays, so signed turn amounts are rejected, not accepted.
        if cat.startswith("P") and not (ch == "-" and s[i + 1 : i + 2].isdigit()):
            out.append(" ")
        else:
            out.append(ch)
    body = " ".join("".join(out).split())
    # Fail-safe toward STOP: "/stop" and "/ stop" are STOP; every other slash form keeps its "/"
    # so it never becomes a command (only "/route" is one).
    return "/" + body if lead and body not in STOP_PHRASES else body


def _parse_turn(s: str) -> Reflex | None:
    parts = s.split(" ")
    if len(parts) not in (2, 3) or parts[0] != "turn" or parts[1] not in ("left", "right"):
        return None
    if len(parts) == 2:
        return Reflex(ReflexKind.TURN, (parts[1],))
    num = parts[2]
    if len(num) > 3 or not (num.isascii() and num.isdigit()):
        return None
    n = int(num)
    if n < _TURN_MIN or n > _TURN_MAX:
        return None
    return Reflex(ReflexKind.TURN, (parts[1], n))


def match(text: str, channel: str) -> Reflex | None:
    """Whole-message reflex match. `channel` is accepted but matching ignores it."""
    del channel
    s = normalise(text)
    if s in STOP_PHRASES:
        return Reflex(ReflexKind.STOP)
    if s in RESUME_PHRASES:
        return Reflex(ReflexKind.RESUME)
    kind = _SIMPLE.get(s)
    if kind is not None:
        return Reflex(kind)
    if s in _TURN_AROUND:  # the ordinary turn path, half a circle
        return Reflex(ReflexKind.TURN, ("left", _TURN_AROUND_DEG))
    return _parse_turn(s)


def match_stop_voice(text: str) -> bool:
    """Voice STOP: whole utterance in STOP_PHRASES, or `stop` as first word of <= 3 words."""
    s = normalise(text)
    if s in STOP_PHRASES:
        return True
    words = s.split(" ")
    if len(words) > 3:
        return False
    return words[0] == "stop"


# --- levels, config, explicit override, tier chain ----------------------------------------

Level = Literal["local", "small", "medium", "large"]
# The only levels a route can carry. Any other model name (xlarge, best, ...) is absent by
# construction and rejected by the config loader.
LEVELS: tuple[Level, ...] = ("local", "small", "medium", "large")
Usage = Literal["green", "amber", "red"]
Mode = Literal["public", "private"]
Tier = Literal["reflex", "explicit", "intents", "knn", "default"]

_MAX_FREE = 16384
_LEVEL_RANK: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}
_ESCALATING_LABELS = ("technical", "planning", "vision")


class ConfigError(ValueError):
    """config/router.toml is missing a key, has a wrong type or names a forbidden level."""


def _level(value: object, where: str) -> Level:
    if not isinstance(value, str) or value not in _LEVEL_RANK:
        raise ConfigError(f"{where}: level {value!r} is not one of {', '.join(LEVELS)}")
    return cast(Level, value)


def _line_map(text: str) -> dict[str, int]:
    """Map dotted keys ("local_first.keep_from", "explicit.rules[2]") to 1-based lines."""
    out: dict[str, int] = {}
    prefix = ""
    arrays: dict[str, int] = {}
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[["):
            name = line[2 : line.index("]]")].strip()
            idx = arrays.get(name, -1) + 1
            arrays[name] = idx
            prefix = f"{name}[{idx}]"
            out[prefix] = n
        elif line.startswith("["):
            prefix = line[1 : line.index("]")].strip()
            out[prefix] = n
        elif "=" in line:
            key = line.split("=", 1)[0].strip()
            out[f"{prefix}.{key}" if prefix else key] = n
    return out


@dataclass(frozen=True)
class ExplicitRule:
    rule_id: str
    pattern: re.Pattern[str]
    level: Level
    line: int
    lead: re.Pattern[str] | None = None  # must match (search) the text before the phrase


@dataclass(frozen=True)
class RouterConfig:
    """Every router threshold, with the toml line each one came from."""

    path: str
    keep_from: float
    keep_below: float
    technical_floor: float
    planning_floor: float
    vision_floor: float
    complexity_step: float
    fallback_level: Level
    negation: re.Pattern[str]
    explicit: tuple[ExplicitRule, ...]
    k: int
    embedder: str
    embedder_path: str
    vote_floor: float
    intents_enabled: bool
    language: str
    amber_cap: Level
    red_cap: Level
    lines: Mapping[str, int] = field(default_factory=dict[str, int])

    def line(self, key: str) -> int:
        return self.lines.get(key, 0)

    def ref(self, key: str) -> str:
        """`router.toml:<line> <key>`: the reference every decision logs."""
        return f"{Path(self.path).name}:{self.line(key)} {key}"

    @staticmethod
    def load(path: str | Path) -> RouterConfig:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{p}: {exc}") from exc
        return RouterConfig.from_dict(data, path=str(p), lines=_line_map(text))

    @staticmethod
    def from_dict(
        data: Mapping[str, object],
        *,
        path: str = "router.toml",
        lines: Mapping[str, int] | None = None,
    ) -> RouterConfig:
        def table(name: str) -> Mapping[str, object]:
            t = data.get(name)
            if not isinstance(t, dict):
                raise ConfigError(f"[{name}] missing")
            return cast(Mapping[str, object], t)

        def num(t: str, key: str) -> float:
            v = table(t).get(key)
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise ConfigError(f"{t}.{key} must be a number")
            return float(v)

        def text_of(t: str, key: str) -> str:
            v = table(t).get(key)
            if not isinstance(v, str) or not v:
                raise ConfigError(f"{t}.{key} must be a non-empty string")
            return v

        lm = dict(lines or {})
        rules_raw = table("explicit").get("rules")
        if not isinstance(rules_raw, list) or not rules_raw:
            raise ConfigError("[[explicit.rules]] missing")
        rules: list[ExplicitRule] = []
        for i, item in enumerate(cast(list[object], rules_raw)):
            if not isinstance(item, dict):
                raise ConfigError(f"explicit.rules[{i}] must be a table")
            r = cast(Mapping[str, object], item)
            rid, pat = r.get("id"), r.get("pattern")
            if not isinstance(rid, str) or not isinstance(pat, str):
                raise ConfigError(f"explicit.rules[{i}] needs id and pattern")
            lead_raw = r.get("only_after")
            if lead_raw is not None and not isinstance(lead_raw, str):
                raise ConfigError(f"explicit.rules[{i}].only_after must be a string")
            try:
                rx = re.compile(pat)
                lead = None if lead_raw is None else re.compile(lead_raw)
            except re.error as exc:
                raise ConfigError(f"explicit.rules[{i}].pattern/only_after: {exc}") from exc
            rules.append(
                ExplicitRule(
                    rid,
                    rx,
                    _level(r.get("level"), f"explicit.rules[{i}]"),
                    lm.get(f"explicit.rules[{i}]", 0),
                    lead,
                )
            )
        lo, hi = num("local_first", "keep_from"), num("local_first", "keep_below")
        if not 0.0 <= lo <= hi <= 1.0:
            raise ConfigError("bias: need 0 <= keep_from <= keep_below <= 1")
        k = int(num("knn", "k"))
        if k < 1:
            raise ConfigError("knn.k must be >= 1")
        fallback_level = _level(table("escalate").get("fallback_level"), "escalate.fallback_level")
        if fallback_level == "local":
            raise ConfigError("escalate.fallback_level must be an escalation level")
        intents_on = table("intents").get("enabled")
        return RouterConfig(
            path=path,
            keep_from=lo,
            keep_below=hi,
            technical_floor=num("escalate", "technical_floor"),
            planning_floor=num("escalate", "planning_floor"),
            vision_floor=num("escalate", "vision_floor"),
            complexity_step=num("escalate", "complexity_step"),
            fallback_level=fallback_level,
            negation=re.compile(text_of("explicit", "cancel_before")),
            explicit=tuple(rules),
            k=k,
            embedder=text_of("knn", "embedder"),
            embedder_path=text_of("knn", "embedder_path"),
            vote_floor=num("knn", "vote_floor"),
            intents_enabled=intents_on is True,
            language=text_of("intents", "language"),
            amber_cap=_level(table("usage").get("amber_cap"), "usage.amber_cap"),
            red_cap=_level(table("usage").get("red_cap"), "usage.red_cap"),
            lines=lm,
        )


def normalise_free(text: str) -> str:
    """Normalisation for free-text tiers (explicit override, complexity, hashing).

    Same steps as `normalise` (NFKC, casefold, drop format characters and emoji modifiers,
    punctuation to space, collapse whitespace) without the 256-character whole-message cap:
    an override inside a long message must still be found. Input is cut at 16384 characters.
    """
    return _normalise_free(text, clauses=False)


_CLAUSE_MARKS = frozenset(".,;:!?")


def normalise_clauses(text: str) -> str:
    """`normalise_free`, except that a clause mark (. , ; : ! ?) becomes a "," token, so a rule's
    `lead` can tell "no idea. work closely" (clause start) from "i work closely drives fail"."""
    return _normalise_free(text, clauses=True)


def _normalise_free(text: str, *, clauses: bool) -> str:
    s = unicodedata.normalize("NFKC", text[:_MAX_FREE]).casefold().translate(_DROPPED)
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if clauses and ch in _CLAUSE_MARKS:
            out.append(" , ")
            continue
        out.append(" " if cat.startswith(("P", "S")) and ch not in "+#" else ch)
    return " ".join("".join(out).split())


@dataclass(frozen=True)
class Override:
    rule_id: str
    level: Level
    line: int


def match_explicit(text: str, cfg: RouterConfig) -> Override | None:
    """First configured override phrase anywhere in the message, unless directly negated. A rule
    with a `lead` matches only where the text before it (clause marks kept as ",") ends with the
    lead: a clause start or an addressing word ("work closely" yes, "i work closely drives" no)."""
    s = normalise_free(text)
    c: str | None = None
    for rule in cfg.explicit:
        if rule.lead is not None:
            c = normalise_clauses(text) if c is None else c
            for m in rule.pattern.finditer(c):
                before = c[: m.start()]
                if rule.lead.search(before) and cfg.negation.search(before) is None:
                    return Override(rule.rule_id, rule.level, rule.line)
            continue
        for m in rule.pattern.finditer(s):
            if cfg.negation.search(s[: m.start()]) is None:
                return Override(rule.rule_id, rule.level, rule.line)
    return None


_STOP_LEADS = frozenset({"stop", "halt", "freeze"})
_STOP_HEAD_WORDS = max(len(p.split(" ")) for p in STOP_PHRASES)


def _stop_head(words: Sequence[str]) -> int:
    """How many leading words form a STOP phrase or a STOP lead word (longest first), else 0."""
    for k in range(min(_STOP_HEAD_WORDS, len(words)), 0, -1):
        head = " ".join(words[:k])
        if head in STOP_PHRASES or head in _STOP_LEADS:
            return k
    return 0


def _stop_words(text: str) -> str:
    """`normalise` without its 256-character cap (input cut at 16384, like `normalise_free`) and
    with symbols kept, so a long "stop, escalate this ..." and "\U0001f6d1 escalate this" are
    seen."""
    s = unicodedata.normalize("NFKC", text[:_MAX_FREE]).casefold().translate(_DROPPED)
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        out.append(" " if cat.startswith("P") else ch)
    return " ".join("".join(out).split())


def _stop_with_override(free: str, cfg: RouterConfig | None) -> bool:
    """A STOP phrase joined to explicit override words, in either order, on `_stop_words` text.
    Override phrases count here with no lead and no negation check (fail-safe: more is STOP).
    `cfg` None (no loadable router.toml): a STOP head followed by any words is STOP."""
    words = free.split(" ") if free else []
    k = _stop_head(words)
    if k and len(words) > k:
        if cfg is None:
            return True
        rest = " ".join(words[k:])
        if any(rule.pattern.search(rest) for rule in cfg.explicit):
            # "stop escalate this", "robot stop, work closely", "stop, don't use the large model"
            return True
    if cfg is None or not words:
        return False
    stripped = free
    for rule in cfg.explicit:
        stripped = rule.pattern.sub(" ", stripped)
    stripped = " ".join(stripped.split())
    return stripped != free and stripped in STOP_PHRASES  # "escalate this, stop!"


def is_stop(text: str, cfg: RouterConfig | None = None) -> bool:
    """THE text STOP matcher. The message gate and `Router.route`'s tier 1 both call it, so
    every message the mind treats as STOP is a STOP at the gate too (EmergencyStop first, exempt
    from the rate limit and the stale guard). STOP is: the whole message a STOP phrase (`match`),
    or a STOP phrase joined to explicit override words in either order ("stop escalate this",
    "stop, escalate this", "escalate this stop"), so override words can never turn a STOP into an
    escalation.
    `cfg` None loads config/router.toml once; if that fails, any STOP head followed by more words
    is STOP. A message starting with "emergency stop" (after an optional name) is STOP too,
    whatever follows ("Emergency stop now"): the EMERGENCY STOP words are never lost to the mind,
    and the gate and the router keep one matcher."""
    s = normalise(text)
    if s in STOP_PHRASES or _starts_emergency(s):
        return True
    if cfg is None:
        try:
            cfg = default_router().cfg
        except (ConfigError, OSError, ValueError, KeyError, TypeError):  # fmt: skip
            cfg = None  # fail-safe: _stop_with_override widens to any STOP head
    return _stop_with_override(_stop_words(text), cfg)


def stop_then_override(text: str, cfg: RouterConfig) -> bool:
    """A STOP phrase joined to an explicit override phrase ("stop escalate this"): the chain answers
    STOP. Kept as a name; `is_stop` is the one matcher."""
    return _stop_with_override(_stop_words(text), cfg)


# --- stop forms -----------------------------------------------------------------------------
# STOP: every form `is_stop` (text) or `match_stop_voice` (voice) matched before this change; it
#   always fires EmergencyStop exactly as before, and now also ends the reply.
# CONVERSATION: added forms that only ask the robot to stop talking; they end the reply, speech and
#   generation, and fire EmergencyStop as well whenever anything moves or may move.
# EMERGENCY: the exact words "emergency stop" (any case, any channel): everything halts and stays
#   halted until the owner's resume.


class StopForm(enum.Enum):
    STOP = "stop"
    CONVERSATION = "conversation"
    EMERGENCY = "emergency"


EMERGENCY_STOP_PHRASE: str = "emergency stop"
_CONVERSATION_RAW = (
    "stop talking",
    "stop that",
    "be quiet",
    "quiet",
    "quiet please",
    "hush",
    "shush",
    "shut up",
    "that will do",
    "that'll do",
    "that is enough",
    "that's enough",
    "enough",
    "never mind",
    "nevermind",
)
CONVERSATION_STOP_PHRASES: frozenset[str] = frozenset(normalise(p) for p in _CONVERSATION_RAW)
_NAME = ROBOT_NAME


def _without_name(s: str) -> str:
    """`s` without one leading and one trailing name word ("robot, be quiet")."""
    words = s.split(" ") if s else []
    if words and words[0] == _NAME:
        words = words[1:]
    if words and words[-1] == _NAME:
        words = words[:-1]
    return " ".join(words)


def _has_emergency(words: Sequence[str]) -> bool:
    return any(words[i] == "emergency" and words[i + 1] == "stop" for i in range(len(words) - 1))


def _starts_emergency(s: str) -> bool:
    """`s` (normalised) starts with "emergency stop" after an optional leading "robot"."""
    words = s.split(" ") if s else []
    if words and words[0] == _NAME:
        words = words[1:]
    return words[:2] == ["emergency", "stop"]


def _is_conversation(text: str) -> bool:
    s = normalise(text)
    return s in CONVERSATION_STOP_PHRASES or _without_name(s) in CONVERSATION_STOP_PHRASES


def stop_form(text: str, cfg: RouterConfig | None = None) -> StopForm | None:
    """The text stop form (message channel and console). `is_stop` decides STOP: a STOP
    message holding the words "emergency stop" is EMERGENCY; a whole-message conversation phrase
    (optionally with "robot") is CONVERSATION; anything else is None (not a stop). The whole
    message "emergency stop" with "robot" before or after it is EMERGENCY too, and so is any
    message starting with "emergency stop" after an optional "robot" ("Emergency stop now",
    "EMERGENCY STOP robot please"), exactly as the voice form."""
    if _starts_emergency(normalise(text)):
        return StopForm.EMERGENCY
    if is_stop(text, cfg):
        return StopForm.EMERGENCY if _has_emergency(_stop_words(text).split(" ")) else StopForm.STOP
    if _is_conversation(text):
        return StopForm.CONVERSATION
    return None


def voice_stop_form(text: str) -> StopForm | None:
    """The voice stop form (partials and finals). `match_stop_voice` is unchanged and decides
    STOP; an utterance starting with "emergency stop" (after an optional "robot") is EMERGENCY
    at any length; a whole-utterance conversation phrase is CONVERSATION."""
    if _starts_emergency(normalise(text)):
        return StopForm.EMERGENCY
    if match_stop_voice(text):
        return StopForm.STOP
    if _is_conversation(text):
        return StopForm.CONVERSATION
    return None


_CODE_HINT = re.compile(
    r"\b(?:code|python|script|function|error|traceback|bug|regex|sql|api|json|yaml|compile|debug|"
    r"algorithm|kernel|config|server|docker|git|terminal)\b"
)
_STEP_HINT = re.compile(
    r"\b(?:plan|schedule|itinerary|compare|trade ?offs?|pros and cons|step by step|"
    r"design|analy[sz]e|strategy|budget|explain why|research|outline|draft|optimi[sz]e|evaluate)\b"
)


def complexity(text: str) -> float:
    """Cheap complexity heuristic in [0, 1]: length, clauses, code and multi-step markers."""
    s = normalise_free(text)
    words = len(s.split())
    score = min(words / 60.0, 0.4)
    score += min(text.count("?") * 0.05 + s.count(" and ") * 0.05, 0.15)
    if _CODE_HINT.search(s):
        score += 0.25
    if _STEP_HINT.search(s):
        score += 0.2
    return round(min(score, 1.0), 3)


@dataclass(frozen=True)
class IntentHit:
    """An intent-sentence match. `complete`: every slot resolved, so the tool runs with no model."""

    intent: str
    tool: str | None
    args: tuple[tuple[str, str | int], ...] = ()
    complete: bool = True
    stub: bool = False


class IntentTier(Protocol):
    def match(self, text: str) -> IntentHit | None: ...


@dataclass(frozen=True)
class Neighbour:
    example_id: str
    similarity: float
    label: str
    level: Level


@dataclass(frozen=True)
class Vote:
    label: str
    confidence: float
    level: Level | None  # weighted level vote of the winning label's neighbours (None: no vote)
    neighbours: tuple[Neighbour, ...]
    scores: tuple[tuple[str, float], ...]


class NeighbourTier(Protocol):
    def classify(self, text: str) -> Vote | None: ...


@dataclass(frozen=True)
class RouteContext:
    channel: str = "message"
    mode: Mode = "private"
    usage: Usage = "green"


@dataclass(frozen=True)
class RouteDecision:
    route_id: str
    tier: Tier
    level: Level | None  # None: handled without a model (reflex or a complete intents hit)
    rule_id: str
    rule_ref: str  # "router.toml:<line> <key>", or "code" for rules that live in code
    reflex: Reflex | None = None
    override: Override | None = None
    intent: IntentHit | None = None
    vote: Vote | None = None
    features: tuple[tuple[str, str | float], ...] = ()
    caps: tuple[str, ...] = ()  # usage or privacy caps that lowered the level

    @property
    def escalates(self) -> bool:
        return self.level is not None and self.level != "local"


def _cap(level: Level, cap: Level) -> Level:
    return cap if _LEVEL_RANK[level] > _LEVEL_RANK[cap] else level


class Router:
    """The tier chain. Pure and synchronous: no I/O after the tiers are loaded."""

    def __init__(
        self,
        cfg: RouterConfig,
        intents: IntentTier | None = None,
        neighbours: NeighbourTier | None = None,
    ) -> None:
        self.cfg = cfg
        self.intents = intents
        self.neighbours = neighbours
        self._seq = itertools.count(1)

    def reload(self, cfg: RouterConfig) -> None:
        """Swap thresholds (SIGHUP or a reload command); the loaded tiers stay."""
        self.cfg = cfg

    def _rid(self) -> str:
        # Counter plus random bytes: the id never carries a hash of the message text.
        h = os.urandom(3).hex()
        return f"r{next(self._seq):05d}-{h}"

    def route(self, text: str, ctx: RouteContext | None = None) -> RouteDecision:
        ctx = ctx or RouteContext()
        cfg = self.cfg
        rid = self._rid()
        cx = complexity(text)
        feats: tuple[tuple[str, str | float], ...] = (
            ("channel", ctx.channel),
            ("mode", ctx.mode),
            ("usage", ctx.usage),
            ("latency_pressure", "voice" if ctx.channel == "voice" else "text"),
            ("complexity", cx),
        )
        # 1. STOP first, untouched: the one matcher the channel gate uses too (is_stop).
        if is_stop(text, cfg):
            # "stop work closely" is STOP, never an escalation
            return RouteDecision(
                rid,
                "reflex",
                None,
                "reflex.stop",
                "code",
                reflex=Reflex(ReflexKind.STOP),
                features=feats,
            )
        reflex = match(text, ctx.channel)
        # 2. Explicit override, before everything except STOP.
        ov = match_explicit(text, cfg)
        if ov is not None:
            key = f"explicit.rules[{[r.rule_id for r in cfg.explicit].index(ov.rule_id)}]"
            level, caps = self._usage_cap(ov.level, ctx, explicit=True)
            return RouteDecision(
                rid,
                "explicit",
                level,
                f"explicit.{ov.rule_id}",
                cfg.ref(key),
                override=ov,
                features=(*feats, ("explicit", ov.rule_id)),
                caps=caps,
            )
        # 3. Other reflexes (fixed commands).
        if reflex is not None:
            return RouteDecision(
                rid,
                "reflex",
                None,
                f"reflex.{reflex.kind.value}",
                "code",
                reflex=reflex,
                features=feats,
            )
        # 4. Intent sentences.
        if self.intents is not None and cfg.intents_enabled:
            hit = self.intents.match(text)
            if hit is not None:
                if hit.stub:
                    return RouteDecision(
                        rid,
                        "intents",
                        "local",
                        f"intents.stub.{hit.intent}",
                        cfg.ref("intents.enabled"),
                        intent=hit,
                        features=feats,
                    )
                if hit.complete:
                    return RouteDecision(
                        rid,
                        "intents",
                        None,
                        f"intents.{hit.intent}",
                        cfg.ref("intents.enabled"),
                        intent=hit,
                        features=feats,
                    )
                return RouteDecision(
                    rid,
                    "intents",
                    "local",
                    f"intents.partial.{hit.intent}",
                    cfg.ref("intents.enabled"),
                    intent=hit,
                    features=feats,
                )
        # 5. Nearest-neighbour vote.
        vote = self.neighbours.classify(text) if self.neighbours is not None else None
        if vote is None:
            return RouteDecision(
                rid, "default", "local", "knn.unavailable", cfg.ref("knn.embedder"), features=feats
            )
        if vote.label == "memory" and ctx.mode == "public":
            return RouteDecision(
                rid,
                "knn",
                "local",
                "privacy.public_memory",
                "code",
                vote=vote,
                features=feats,
                caps=("privacy",),
            )
        mins = {
            "technical": ("escalate.technical_floor", cfg.technical_floor),
            "planning": ("escalate.planning_floor", cfg.planning_floor),
            "vision": ("escalate.vision_floor", cfg.vision_floor),
        }
        if vote.label in mins:
            key, floor = mins[vote.label]
            if vote.confidence >= floor and vote.level == "local":
                # Clearly this label, but its nearest examples are ones the local model handles.
                return RouteDecision(
                    rid, "knn", "local", f"knn.level_local.{vote.label}", cfg.ref(key),
                    vote=vote, features=feats,
                )  # fmt: skip
            if vote.confidence >= floor:
                level: Level = cfg.fallback_level if vote.level is None else vote.level
                rule = f"knn.escalate.{vote.label}"
                if cx >= cfg.complexity_step and level != "large":
                    level = LEVELS[_LEVEL_RANK[level] + 1]
                    rule += ".bumped"
                level, caps = self._usage_cap(level, ctx, explicit=False)
                return RouteDecision(
                    rid, "knn", level, rule, cfg.ref(key), vote=vote, features=feats, caps=caps
                )
            if vote.confidence >= cfg.keep_from:
                return RouteDecision(
                    rid,
                    "knn",
                    "local",
                    f"local_first.borderline.{vote.label}",
                    cfg.ref("local_first.keep_below"),
                    vote=vote,
                    features=feats,
                )
            return RouteDecision(
                rid,
                "knn",
                "local",
                f"local_first.low.{vote.label}",
                cfg.ref("local_first.keep_from"),
                vote=vote,
                features=feats,
            )
        return RouteDecision(
            rid,
            "knn",
            "local",
            f"knn.local.{vote.label}",
            cfg.ref("knn.k"),
            vote=vote,
            features=feats,
        )

    def _usage_cap(
        self, level: Level, ctx: RouteContext, *, explicit: bool
    ) -> tuple[Level, tuple[str, ...]]:
        """Usage caps: AMBER no automatic large level; RED local only (explicit asks too)."""
        if ctx.usage == "red":
            capped = _cap(level, self.cfg.red_cap)
            return capped, (("usage.red",) if capped != level else ())
        if ctx.usage == "amber" and not explicit:
            capped = _cap(level, self.cfg.amber_cap)
            return capped, (("usage.amber",) if capped != level else ())
        return level, ()


def neighbours_of(seq: Sequence[Neighbour]) -> list[dict[str, str | float]]:
    """Neighbour list in the log shape (ids and similarities only, never example text)."""
    return [{"id": n.example_id, "sim": round(n.similarity, 4), "label": n.label} for n in seq]


# ---- module-level entries for callers that hold no router ------------------------------------
ROUTER_TOML = Path(__file__).resolve().parents[3] / "config" / "router.toml"
_DEFAULT: list[Router] = []


def default_router() -> Router:
    """A Router over config/router.toml with no intent or neighbour tier (pure; loaded once).
    The running mind builds its own router with both tiers; these wrappers are for callers that
    hold no router (acceptance checks, `explain`-style tools)."""
    if not _DEFAULT:
        _DEFAULT.append(Router(RouterConfig.load(ROUTER_TOML)))
    return _DEFAULT[0]


def match_override(text: str) -> Override | None:
    """The explicit override (after STOP, before every tier) for `text`, or None."""
    return match_explicit(text, default_router().cfg)


def route(text: str, channel: str = "message") -> RouteDecision:
    """The tier chain for `text` on `channel` (default context otherwise)."""
    return default_router().route(text, RouteContext(channel=channel))
