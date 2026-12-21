# aibrain: a local-first AI robot assistant with AI agent guardrails enforced in code

The core of an agent system that runs a small home robot from an 8 GB MacBook Air, with taint-checked commands, a safety governor and human-in-the-loop approval for risky actions, all runnable against a simulator.

![AI agent guardrails: four layers send requests through one governor in front of the body port, and STOP goes around it](docs/img/layers.svg)

The robot is an Enabot EBO SE. A local LLM (llama.cpp) handles most turns; a larger hosted model is used only on escalation. The LLM is never in the real-time control loop. Safety and privacy are enforced in code at single choke points, never in prompts.

It is the part of the private project I can publish, and runs with no robot, no model and no network. This repo was published as a snapshot on Dec 21, 2026; the private history stays private.

## Try it in two minutes

You need Python 3.14. The pins are exact.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
PYTHONPATH=src .venv/bin/python -m aibrain.demo
```

`uv sync` should also work, but I have not tested it for this copy.

```text
1. Taint: who said it decides what it can do
   a voice in the room: 'drive on' origin=heard_ambient   -> refused: origin_not_allowed
   frames sent to the robot: 0
   the owner asks for axis 0.9   origin=owner_verified  -> refused: axis_over_cap
   (the cap is 0.4; over the cap is refused, never clamped)
   the owner asks for axis 0.3   origin=owner_verified  -> moving, motors (+0.3, +0.0)
   burst ended ok=True, motors (+0.0, +0.0)
   is "don't stop" a STOP? False.  Is 'robot, stop'? True
   a voice in the room: 'stop'    origin=heard_ambient   -> stop sent: True
   a voice in the room: 'resume'  origin=heard_ambient   -> latch cleared: False
   the owner says 'resume'       origin=owner_verified  -> latch cleared: True

2. Tier 2: closing runs at once for the owner, anything else needs a one-time ticket
   ambient speech asks to set the dial     -> denied: origin
   the local model asks to set the dial    -> denied: local_llm
   the owner asks to OPEN the door         -> denied: close_only
   the owner asks to close the door        -> done, runs: 1
   (close-now: the owner's own close needs no second yes)
   the owner asks to set the dial to 3     -> needs_confirm: confirm
   prompt to the owner: You asked me to set the example dial target level to 3 (by voice, 14:05). Confirm? Reply YES 4827 within 60 seconds.
   5 s later a voice in the room: 'yes'      -> denied: origin, runs: 1
   a stranger replies YES 4827             -> denied: sender_not_owner
   the owner replies YES 4827              -> done, runs: 2
   the same reply again                    -> denied: no_open_ticket, runs: 2
   audit rows written: 13

3. Deadman: motion needs a fresh setpoint, and a stalled brain is stopped from outside
   driving, setpoints refreshed at 15 Hz, each valid 350 ms
   the sender wedges: no more setpoints, and no stop either
   +350 ms: motors (+0.3, +0.0)
   +351 ms: motors (+0.0, +0.0)  cause=deadman
   driving again; this time the event loop itself stops beating
   200 ms without a heartbeat: watchdog fired=False
   300 ms without a heartbeat: watchdog fired=True
   emergency stop thread reached the link: motors (+0.0, +0.0)
   the burst reports: stopped; port halted=True
   a new drive before the owner resumes -> refused: halted
```

The ticket code and the clock are fixed so every run prints the same. In scene 3 the deadman cut is the simulated link; the watchdog and the stop thread are the brain's own.

## Why AI agent safety belongs in code, not prompts

A robot that listens to a room hears everything in it, including speech not meant for it. A language model that can be talked into things should not decide whether wheels turn or a door closes. Here the model can only ask. Code decides, and the first thing it checks is where the instruction came from.

The same pattern fits marketing and go-to-market work, where an agent sends email or changes a CRM record. Label where each instruction came from, have a person approve the risky actions with a one-time ticket, and make code the gate.

## How it works

| Piece | What it does | Where |
|---|---|---|
| Origin taint | every instruction carries where it came from and content never upgrades it: the prompt injection defence | [core/events.py](src/aibrain/core/events.py) |
| Body governor | pure rules for every motion request | [body/governor_rules.py](src/aibrain/body/governor_rules.py) |
| Body port | the one door to motion; never gates STOP | [body/port.py](src/aibrain/body/port.py) |
| Reflexes | loop watchdog, battery floor, an emergency stop on its own thread | [body/reflexes.py](src/aibrain/body/reflexes.py), [body/emergency.py](src/aibrain/body/emergency.py) |
| Router | decides without a model what handles a message | [mind/router.py](src/aibrain/mind/router.py) |
| Human-in-the-loop confirmation tickets | single-use, 60-second tickets. The owner's own close runs at once (close-now). | [confirm/flow.py](src/aibrain/confirm/flow.py), [confirm/tickets.py](src/aibrain/confirm/tickets.py) |
| Memory privacy gate | the only function that turns memory into text for an outside model | [memory/packets.py](src/aibrain/memory/packets.py) |
| Resource governor | sheds load as memory runs short; never touches the stop path | [core/governor.py](src/aibrain/core/governor.py) |
| Supervisor | heartbeats, health probes, restarts | [core/supervisor.py](src/aibrain/core/supervisor.py) |
| Simulated robot link | runs all of the above with no robot | [sim/link.py](src/aibrain/sim/link.py) |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the processes and data flows. [docs/SAFETY.md](docs/SAFETY.md) lists each safety rule with its file and test.

## What is published and what is not

The private project is about 137,000 lines of Python source, plus Swift, with 1,100 test files, built in eight weeks (Sep 29 to Nov 24, 2026). This repo holds about 11,000 lines of source and its tests.

The home, navigation and messaging modules are private because they describe my home. Voice, perception and identity are private because they depend on personal data. The robot link is private and not part of this repo.

Written for this repo (labelled): `sim/`, the demo, `body/link_api.py`, the supervisor's `main()`, `ConfirmFlow.request`, the routing examples, and their tests. The supervisor is trimmed and says so. A review before publishing changed code too; [NOTES.txt](NOTES.txt) lists what it found.

## Setup for real use

You can't drive a robot from this repo alone. To use the core with your own link, implement `BridgeLike` from [body/port.py](src/aibrain/body/port.py), as [sim/link.py](src/aibrain/sim/link.py) does.

| Setting | Where |
|---|---|
| Core configuration | `<data root>/config/config.toml`, mode 0600. Every key is in [config.example.toml](src/aibrain/core/config.example.toml). |
| Data root | `AIBRAIN_DATA_ROOT`. Default `~/Library/Application Support/Aibrain`. |
| Router rules | [config/router.toml](config/router.toml). The override phrases are examples. |
| Service registry | [config/services.example.toml](config/services.example.toml) |
| Tokens | Keychain item `aibrain-api-bearer`, or a 0600 file under `<data root>/secrets/` |
| Gate and tests | `AIBRAIN_PY`, `AIBRAIN_COV_MIN`, `AIBRAIN_GATE_LOG`, `AIBRAIN_WALLCLOCK_SLACK`: see [ops/gate/gate.sh](ops/gate/gate.sh). [models.lock](models.lock) lists pinned public model files; nothing downloads them. |

## What went wrong along the way

- **The governor fought itself (Nov 15, 2026).** Unloading the local model freed about 3.3 GB, which cleared the signal that caused the unload, so the model reloaded and the signal came back. The fix was a hold before a restore that doubles each time.
- **Tests passed on inputs the system can't produce (Oct 9, 2026).** One review found three faults in code that had passed every unit test. A regression test now builds its input through the producing code or a recorded trace.
- **The review of this copy found holes in claims I had written down.** An ambient "yes" could confirm a ticket, and "please stop" was not a stop. Both are fixed, with tests.

## Tests

```bash
.venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m tests.eval.routing
ops/gate/gate.sh fast
```

About 3,000 tests in about 35 seconds on the MacBook Air. They cover the taint rules, the governor's decision for every origin and state, the stop path under a blocked event loop, the ticket state machine, the privacy gate, and the body port over the simulated link. The gate runs ruff, a secrets scanner, a critical-paths check and the tests.

GitHub runs the lint, the secrets scan and the tests on a macOS runner on every push to `main`.

## Limits and safety notes

- In this repo an origin is a label the caller passes. The code that assigns it (identity, the allow-list) is in the private modules.
- Everything here was tested against fakes and a simulated link. Nothing in it has been shown to make a physical robot safe.
- The voice-turn motion gate does not follow a hop through a raw thread. [docs/SAFETY.md](docs/SAFETY.md) lists this and the other known limits.
- Not affiliated with Enabot.

## How I built this

I built this with Claude Code. The goal, the safety rules and the decisions along the way were mine. Claude Code wrote most of the code and the tests to my direction.

The private project is about 137,000 lines of source built this way in eight weeks, so what this repo shows is the direction, the rules and the review, not typing.

## Licence

All rights reserved. The source is published to be read. If you'd like to use any of it, ask me first. See [LICENSE](LICENSE).
