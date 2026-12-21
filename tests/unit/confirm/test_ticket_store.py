# Written for this repo (not from the private project).
"""The ticket file is opened without following links, and codes are stored salted."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import pytest

from aibrain.confirm import tickets as tk
from aibrain.confirm import types as T
from aibrain.core.events import Origin

pytestmark = pytest.mark.unit

OWNER = "example-owner"
HANDLE = "example-owner@example.com"
DIAL = T.Target(key="example-dial-1", service_type="dial", service_name="example dial")
DIAL_2 = T.Target(key="example-dial-2", service_type="dial", service_name="second example dial")


class Audit:
    def append(self, event: T.AuditEvent) -> None:
        return None


def book_at(path: str | Path, code: str = "4827") -> tk.TicketBook:
    return tk.TicketBook(
        path, owners={OWNER: HANDLE}, audit=Audit(), clock=lambda: 1_000.0,
        code_source=lambda: code,
    )  # fmt: skip


def ask(target: T.Target) -> T.Tier2Request:
    return T.Tier2Request(
        target=target,
        characteristic="target_level",
        value=3,
        requester_person_id=OWNER,
        caller=T.Caller.OWNER,
        channel=T.Channel.VOICE,
        origin=Origin.OWNER_VERIFIED,
        mode=T.Mode.PRIVATE,
        owner_intent_matches=True,
    )


def test_a_new_store_is_a_private_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "tickets.sqlite3"
    old = os.umask(0)
    try:
        book = book_at(path)
    finally:
        os.umask(old)
    book.close()
    st = os.lstat(path)
    assert stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600


def test_a_loose_existing_store_is_tightened(tmp_path: Path) -> None:
    path = tmp_path / "tickets.sqlite3"
    path.touch()
    path.chmod(0o644)
    book_at(path).close()
    assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600


def test_a_symlinked_store_is_refused_and_its_target_untouched(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("not a ticket store\n", encoding="utf-8")
    elsewhere.chmod(0o644)
    link = tmp_path / "tickets.sqlite3"
    os.symlink(elsewhere, link)
    with pytest.raises(tk.TicketStoreError):
        book_at(link)
    assert elsewhere.read_text(encoding="utf-8") == "not a ticket store\n"
    assert stat.S_IMODE(os.lstat(elsewhere).st_mode) == 0o644
    dangling = tmp_path / "dangling.sqlite3"
    os.symlink(tmp_path / "nowhere", dangling)
    with pytest.raises(tk.TicketStoreError):
        book_at(dangling)
    assert not (tmp_path / "nowhere").exists()


def test_a_hard_linked_or_non_regular_store_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.sqlite3"
    real.touch()
    os.link(real, tmp_path / "second-name.sqlite3")
    with pytest.raises(tk.TicketStoreError):
        book_at(real)
    with pytest.raises(tk.TicketStoreError):
        book_at(tmp_path)  # a directory


def test_equal_codes_are_stored_as_different_salted_values() -> None:
    book = book_at(":memory:")
    try:
        a = book.propose(ask(DIAL))
        # the same code again for another target: the code source is asked until the code is
        # fresh for this handle, so void the first ticket to let the same digits through
        assert a.ticket_id is not None and book.void(a.ticket_id, "test")
        b = book.propose(ask(DIAL_2))
        assert b.ticket_id is not None
        ta, tb = book.get(a.ticket_id), book.get(b.ticket_id)
        assert ta is not None and tb is not None
        salt_a, _, digest_a = ta.code_hash.partition("$")
        salt_b, _, digest_b = tb.code_hash.partition("$")
        assert len(bytes.fromhex(salt_a)) == tk.CODE_SALT_BYTES and salt_a != salt_b
        assert digest_a != digest_b
        assert book.code_matches(ta, "4827") and book.code_matches(tb, "4827")
        assert not book.code_matches(ta, "4828")
    finally:
        book.close()


def test_the_stored_value_is_not_a_bare_hash_of_the_code() -> None:
    book = book_at(":memory:")
    try:
        out = book.propose(ask(DIAL))
        t = book.get(out.ticket_id or "")
        assert t is not None
        bare = hashlib.sha256(f"{t.action_hash}|{t.handle}|4827".encode()).hexdigest()
        assert bare not in t.code_hash
        assert "4827" not in t.code_hash.partition("$")[0]
    finally:
        book.close()


@pytest.mark.parametrize("stored", ["", "$", "zz$00", "00$", "abcd", "00" * 16, "00" * 15 + "$00"])
def test_a_malformed_stored_value_matches_no_code(stored: str) -> None:
    assert not tk._code_ok(stored, "a" * 64, HANDLE, "0000")  # pyright: ignore[reportPrivateUsage]


def test_a_fixed_salt_gives_a_repeatable_value_and_another_salt_a_different_one() -> None:
    one = tk._code_hash("a" * 64, HANDLE, "1234", salt=b"\x01" * 16)  # pyright: ignore[reportPrivateUsage]
    assert one == tk._code_hash("a" * 64, HANDLE, "1234", salt=b"\x01" * 16)  # pyright: ignore[reportPrivateUsage]
    assert one != tk._code_hash("a" * 64, HANDLE, "1234", salt=b"\x02" * 16)  # pyright: ignore[reportPrivateUsage]
    assert tk._code_ok(one, "a" * 64, HANDLE, "1234")  # pyright: ignore[reportPrivateUsage]
    assert not tk._code_ok(one, "a" * 64, "someone-else@example.com", "1234")  # pyright: ignore[reportPrivateUsage]
