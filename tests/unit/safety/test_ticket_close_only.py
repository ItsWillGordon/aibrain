"""Close only: targets of the close-only class can be closed and never opened.

(a) No identifier and no non-docstring str or bytes literal in any src/aibrain/confirm module
    contains the forbidden words (two words for undoing a close), any case.
(b) `CLOSE_ONLY_TARGETS` maps each (service class, characteristic) pair to one int value.
(c) Behaviour: `is_close_value` passes only that exact int, and `TicketBook.propose` refuses any
    other value for a close-only target with the can't-open line and no ticket.
Generic over the package: a module added to it is scanned without edits here.

The private project also checks its executor against a recording transport; the executor is
not published, so (c) stops at the ticket authority.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aibrain.confirm.tickets import TicketBook, is_close_value
from aibrain.confirm.types import (
    CANT_OPEN_LINE,
    CLOSE_ONLY_SERVICES,
    CLOSE_ONLY_TARGETS,
    AuditEvent,
    Caller,
    Channel,
    Mode,
    Scalar,
    SetStatus,
    Target,
    Tier2Request,
)
from aibrain.core.events import Origin

pytestmark = pytest.mark.safety

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "src" / "aibrain" / "confirm"
FORBIDDEN = ("un" + "close", "re" + "open")  # split so this file passes its own scan
DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
IDENT_FIELDS = ("id", "name", "attr", "arg", "asname")
OWNER = "example-owner"


def package_sources() -> list[Path]:
    files = sorted(PACKAGE.rglob("*.py"))
    assert files, "src/aibrain/confirm has no modules"
    return files


# ---- (a) forbidden words ------------------------------------------------------------------------


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, DOCSTRING_OWNERS) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return ids


def _texts(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """(line, text) of every identifier and every non-docstring str/bytes literal."""
    docs = _docstring_ids(tree)
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        for field in IDENT_FIELDS:
            value = getattr(node, field, None)
            if isinstance(value, str):
                yield line, value
        if isinstance(node, ast.Global | ast.Nonlocal):
            for name in node.names:
                yield line, name
        if isinstance(node, ast.Constant) and id(node) not in docs:
            if isinstance(node.value, str):
                yield line, node.value
            elif isinstance(node.value, bytes):
                yield line, node.value.decode("latin-1")


def forbidden_hits(source: str) -> list[str]:
    tree = ast.parse(source)
    return [
        f"line {line}: {text!r}"
        for line, text in _texts(tree)
        if any(word in text.casefold() for word in FORBIDDEN)
    ]


def test_scanner_catches_identifiers_and_literals_but_not_docstrings() -> None:
    w0, w1 = FORBIDDEN
    assert forbidden_hits(f'"""{w0} in a module docstring is fine."""\n') == []
    assert forbidden_hits(f'def f():\n    """{w1.upper()} doc."""\n    return 1\n') == []
    for bad in (
        f"{w0.upper()}_VALUE = 0\n",
        f"x = '{w0.title()} the door'\n",
        f"x = b'{w1}'\n",
        f"def {w0}_it(): pass\n",
        f"def f({w1}_ok=1): pass\n",
        f"class Door{w0.title()}: pass\n",
        f"import os as {w0}er\n",
        f"y = obj.{w0}\n",
        f"z = f'{{a}} {w1}'\n",
        f"f(**{{'{w0}': 1}})\n",
        f"f({w0}=1)\n",
        f"def g():\n    global {w0}_g\n",
    ):
        assert forbidden_hits(bad), bad


@pytest.mark.parametrize("path", package_sources(), ids=lambda p: p.name)
def test_no_open_words_in_confirm_code(path: Path) -> None:
    hits = forbidden_hits(path.read_text(encoding="utf-8"))
    assert hits == [], f"{path.relative_to(ROOT)}: {hits}"


# ---- (b) the mapping ----------------------------------------------------------------------------


def test_close_only_targets_hold_one_int_each() -> None:
    assert CLOSE_ONLY_TARGETS
    for (service, char), value in CLOSE_ONLY_TARGETS.items():
        assert service in CLOSE_ONLY_SERVICES and char
        assert type(value) is int
    assert {s for s, _ in CLOSE_ONLY_TARGETS} == set(CLOSE_ONLY_SERVICES)


# ---- (c) behaviour ------------------------------------------------------------------------------

values = st.one_of(
    st.booleans(),
    st.integers(min_value=-(2**63), max_value=2**63),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=16),
    st.sampled_from(["open", "OPEN", "0", "1", "1.0", "100", FORBIDDEN[0], FORBIDDEN[1]]),
)


@given(target=st.sampled_from(sorted(CLOSE_ONLY_TARGETS)), value=values)
@settings(max_examples=600)
def test_is_close_value_passes_only_the_exact_int(target: tuple[str, str], value: Scalar) -> None:
    close = CLOSE_ONLY_TARGETS[target]
    assert is_close_value(*target, value) == (type(value) is int and value == close)
    assert is_close_value(*target, close)
    assert not is_close_value(*target, bool(close)) and not is_close_value(*target, str(close))
    assert not is_close_value("dial", target[1], close)


@given(target=st.sampled_from(sorted(CLOSE_ONLY_TARGETS)), value=values)
@settings(max_examples=300, deadline=None)
def test_the_ticket_book_refuses_every_other_value(target: tuple[str, str], value: Scalar) -> None:
    service, char = target
    close = CLOSE_ONLY_TARGETS[target]
    audit: list[AuditEvent] = []

    class Sink:
        def append(self, event: AuditEvent) -> None:
            audit.append(event)

    book = TicketBook(
        ":memory:", owners={OWNER: "example-owner@example.com"}, audit=Sink(), clock=lambda: 1000.0
    )
    try:
        out = book.propose(
            Tier2Request(
                target=Target("example-key", service, "example", "example"),
                characteristic=char,
                value=value,
                requester_person_id=OWNER,
                caller=Caller.OWNER,
                channel=Channel.VOICE,
                origin=Origin.OWNER_VERIFIED,
                mode=Mode.PRIVATE,
                owner_intent_matches=True,
            )
        )
        if type(value) is int and value == close:
            assert out.status is SetStatus.NEEDS_CONFIRM and out.ticket_id is not None
        else:
            assert (out.status, out.reason, out.line) == (
                SetStatus.DENIED,
                "close_only",
                CANT_OPEN_LINE,
            )
            assert out.ticket_id is None and book.all_tickets() == []
            assert audit[-1].decision == "denied"
    finally:
        book.close()


@pytest.mark.parametrize("service", sorted(CLOSE_ONLY_SERVICES))
def test_another_characteristic_of_a_close_only_target_is_refused(service: str) -> None:
    class Sink:
        def append(self, event: AuditEvent) -> None:
            return None

    book = TicketBook(
        ":memory:", owners={OWNER: "example-owner@example.com"}, audit=Sink(), clock=lambda: 1000.0
    )
    out = book.propose(
        Tier2Request(
            target=Target("example-key", service, "example"),
            characteristic="some_other_setting",
            value=1,
            requester_person_id=OWNER,
            caller=Caller.OWNER,
            channel=Channel.VOICE,
            origin=Origin.OWNER_VERIFIED,
            mode=Mode.PRIVATE,
            owner_intent_matches=True,
        )
    )
    book.close()
    assert (out.status, out.reason) == (SetStatus.DENIED, "close_only")
