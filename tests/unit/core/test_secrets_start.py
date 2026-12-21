"""The core's start-time token read retries a slow Keychain within a 15 s
monotonic deadline, then fails as before. Fake providers, fake sleep and a fake clock only; the
real Keychain is never called."""

from __future__ import annotations

import pytest

from aibrain.core.secrets import CORE_TOKEN_SERVICE, SecretError, core_token_at_start

pytestmark = pytest.mark.unit


class Clock:
    def __init__(self) -> None:
        self.t = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class Flaky:
    """None for the first `misses` calls, each lookup costing `cost` s on the clock (a Keychain
    lookup that ran into its 3 s timeout), then a value."""

    def __init__(self, clock: Clock, misses: int, cost: float = 3.0) -> None:
        self.clock, self.misses, self.cost, self.calls = clock, misses, cost, 0

    def get(self, name: str) -> str | None:
        assert name == CORE_TOKEN_SERVICE
        self.calls += 1
        self.clock.t += self.cost
        return None if self.calls <= self.misses else "example-core-token"


def read(clock: Clock, prov: Flaky, fallback: Flaky | None = None) -> str:
    return core_token_at_start(prov, fallback, sleep=clock.sleep, clock=clock)


def test_a_slow_keychain_at_login_no_longer_crashes_the_start() -> None:
    clock = Clock()
    prov = Flaky(clock, 1)
    assert read(clock, prov) == "example-core-token"
    assert prov.calls == 2 and clock.slept == [5.0] and clock.t - 100.0 == 11.0


def test_worst_case_never_exceeds_the_15_s_deadline() -> None:
    clock = Clock()
    prov = Flaky(clock, 99)  # every lookup times out at 3 s
    with pytest.raises(SecretError, match="core token not available"):
        read(clock, prov)
    assert clock.t - 100.0 <= 15.0, "the whole read stays within the deadline"
    assert prov.calls == 2 and clock.slept == [5.0]  # 3 + 5 + 3 = 11; a third would end at 19


def test_fast_misses_get_more_attempts_inside_the_deadline() -> None:
    clock = Clock()
    prov = Flaky(clock, 99, cost=0.0)  # item absent: the lookup answers at once
    with pytest.raises(SecretError):
        read(clock, prov)
    assert prov.calls == 3 and clock.slept == [5.0, 5.0] and clock.t - 100.0 <= 15.0


def test_the_fallback_file_is_tried_on_every_attempt() -> None:
    clock = Clock()
    assert read(clock, Flaky(clock, 99, cost=0.0), Flaky(clock, 1, cost=0.0)) == (
        "example-core-token"
    )
    assert clock.slept == [5.0]


def test_first_hit_never_sleeps() -> None:
    clock = Clock()
    assert read(clock, Flaky(clock, 0)) == "example-core-token" and clock.slept == []
