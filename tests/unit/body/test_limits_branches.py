"""Branch coverage of `Limits`: the battery-threshold finiteness check.

Inputs are what the real producer feeds: `limits_from_config` builds Limits from the config's
battery section, so a NaN or an inf threshold reaching Limits is refused (no motion rules from it).
"""

from __future__ import annotations

import math

import pytest

from aibrain.body import governor_rules as gr

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("field", ["warn_pct", "dock_pct", "hard_pct"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_battery_threshold_is_refused(field: str, bad: float) -> None:
    kw = {"warn_pct": 30.0, "dock_pct": 25.0, "hard_pct": 10.0, field: bad}
    with pytest.raises(ValueError, match="battery thresholds must be finite"):
        gr.Limits(axis_cap=0.5, max_burst_s=1.5, **kw)


def test_finite_thresholds_in_order_are_accepted() -> None:
    lim = gr.Limits(axis_cap=0.5, max_burst_s=1.5, warn_pct=30.0, dock_pct=25.0, hard_pct=10.0)
    assert (lim.warn_pct, lim.dock_pct, lim.hard_pct) == (30.0, 25.0, 10.0)
