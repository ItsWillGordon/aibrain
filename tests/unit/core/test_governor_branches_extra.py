"""Branch coverage for the shedders.json write-failure paths (the `_atomic_write_json` cleanup
and the `_save_book` warning).

The failure is a real one the producer meets: the book path is a directory (os.replace refuses),
so ShedBook.save raises after removing its temp file, and the Governor keeps running on a failed
save (a state-file problem never stops the core governor).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aibrain.core.clock import ManualClock
from aibrain.core.governor import Governor, ShedBook

pytestmark = pytest.mark.unit


def blocked_book(tmp_path: Path) -> tuple[ShedBook, Path]:
    target = tmp_path / "shedders.json"
    target.mkdir()
    (target / "keep").write_text("x", encoding="utf-8")  # a non-empty dir: replace must fail
    return ShedBook(target), target


def test_a_failed_save_removes_its_temp_file_and_raises(tmp_path: Path) -> None:
    book, target = blocked_book(tmp_path)
    book.record_shed("llm", 900.0)
    with pytest.raises(OSError):
        book.save()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shedders.json"]  # no temp left
    assert target.is_dir() and (target / "keep").read_text(encoding="utf-8") == "x"


def test_governor_survives_a_book_it_cannot_write(tmp_path: Path) -> None:
    book, _ = blocked_book(tmp_path)
    gov = Governor(ManualClock(1_000_000_000_000), book=book)
    gov.record_shed_result("llm", 1500.0, 600.0)  # logs a warning, never raises
    assert gov.book.stats["llm"].est_mb == pytest.approx(900.0)
    assert gov.book.stats["llm"].sheds == 1
