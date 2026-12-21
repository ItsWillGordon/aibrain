# Written for this repo (not from the private project).
"""The README demo runs, and says what the README shows it saying."""

from __future__ import annotations

import pytest

from aibrain import demo

pytestmark = pytest.mark.sim


@pytest.mark.asyncio
async def test_the_demo_tells_the_same_story_every_run(capsys: pytest.CaptureFixture[str]) -> None:
    await demo.main()
    first = capsys.readouterr().out
    await demo.main()
    assert capsys.readouterr().out == first
    for line in (
        "origin=heard_ambient   -> refused: origin_not_allowed",
        "frames sent to the robot: 0",
        "origin=owner_verified  -> refused: axis_over_cap",
        "origin=heard_ambient   -> stop sent: True",
        "origin=heard_ambient   -> latch cleared: False",
        "ambient speech asks to set the dial     -> denied: origin",
        "the owner asks to OPEN the example door -> denied: close_only",
        "the owner asks to close the example door-> done, runs: 1",
        "the owner asks to set the dial to 3     -> needs_confirm",
        "5 s later a voice in the room: 'yes'      -> denied: origin, runs: 1",
        "the owner replies YES 4827              -> done, runs: 2",
        "the same reply again                    -> denied: no_open_ticket, runs: 2",
        "+351 ms: motors (+0.0, +0.0)  cause=deadman",
        "300 ms without a heartbeat: watchdog fired=True",
        "a new drive before the owner resumes -> refused: halted",
    ):
        assert line in first, line
