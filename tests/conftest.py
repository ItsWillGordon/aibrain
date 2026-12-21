"""Marks every test by the tests/<suite>/ directory it lives in, so `pytest -m unit` or
`pytest -m safety` selects a suite without a decorator on each test."""

from pathlib import Path

import pytest

SUITES = {"unit": "unit", "sim": "sim", "eval": "eval"}
TESTS = Path(__file__).resolve().parent
SAFETY_TIMEOUT_S = 60


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        try:
            rel = Path(str(item.fspath)).resolve().relative_to(TESTS).parts
        except ValueError:
            continue
        if rel and rel[0] in SUITES:
            item.add_marker(SUITES[rel[0]])
        if len(rel) > 1 and rel[0] == "unit" and rel[1] == "safety":
            item.add_marker("safety")
            # a protected test must not be cut short by the global 10 s timeout
            if item.get_closest_marker("timeout") is None:
                item.add_marker(pytest.mark.timeout(SAFETY_TIMEOUT_S))
