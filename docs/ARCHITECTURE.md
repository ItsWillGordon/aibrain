# Architecture

This is a public rewrite of the design document the private project is built from. It describes the whole system, and says for each part whether its code is in this repo. Anything about my home is left out. Numbers marked "estimate" were design estimates written before the part was built. They are not measurements.

## 1. Principles

1. Four layers, and the LLM is never in the real-time control loop. Reflexes are code and instant. Skills are code. Deliberation is the local LLM, with a larger hosted model only on escalation. Reflection runs offline while the robot is docked.
2. Safety and privacy are enforced in code at single choke points: the body port behind the governor, the memory privacy gate, Tier-2 confirmation tickets and the escalation launcher. Prompts are never the enforcement layer.
3. The router is local-first and biased toward speed. It escalates only when clearly needed, on failure, or when the owner asks.
4. Prompts stay small. The system block is byte-stable, changing state rides in the newest user turn, memory is fetched on demand inside a hard budget, and an escalation gets a pointer to files instead of the files.
5. One asyncio core plus isolated workers. Any worker can die or be unloaded without touching the stop path.
6. Defaults fail safe: public mode when unsure, nothing stored for unknown people, confirmation for unknown targets, and motion only while the deadman is fed.
7. Everything on the host is reversible: an install manifest, a health gate, pinned versions.

## 2. Processes

Every listener binds to 127.0.0.1 or to a Unix socket with mode 0600. Every service is a per-user launchd agent named `dev.aibrain.*`.

| Process | Language | Port or socket | Role | In this repo |
|---|---|---|---|---|
| `dev.aibrain.brain` | Python 3.14, asyncio | 47113 HTTP API, 47127 MCP server, 47192 status page, `run/core.sock` | event bus, body port and governor, router, dialogue, memory, escalation launcher | bus, events, body port, governor rules, reflexes, router, tickets and packets are here. Dialogue, memory store, MCP server and status page are private. |
| `dev.aibrain.localmodel` | llama.cpp `llama-server` | 47149 | the local LLM | the L3 shedder that unloads it is here |
| `dev.aibrain.vision` | Swift | 47161, `run/perception.sock` | video decode, on-device vision, speech to text | private |
| `dev.aibrain.speech` | Python worker | `run/voice.sock` | wake word, voice activity, turn detection, text to speech | private |
| `dev.aibrain.robotlink` | private | 47178, loopback only | the robot link: control, video and audio out, talkback in, telemetry | private and not part of this repo. `aibrain.sim.link` stands in for it. |
| `dev.aibrain.helper` | Swift | `run/host.sock` | the only holder of the operating system's privacy grants | private |
| `dev.aibrain.watch` | Python, stdlib and psutil | none | heartbeats, health probes, restarts with a crash-loop ladder, the resource governor's sampler | here, trimmed |
| `dev.aibrain.awake` | system tool | none | keep-awake assertion | the check for it is here |

Design estimates of resident memory on the 8 GB machine, written before the build: core 0.12 to 0.25 GB, local LLM 1.0 to 2.2 GB depending on the model, voice 0.1 to 0.75 GB, perception 0.1 to 0.35 GB. The first design sum for an engaged session with a desktop app open was 6.8 to 9.7 GB (estimate), which is over the machine in part of the range. That gap is why the resource governor in section 8 exists.

## 3. IPC rules

- Own workers talk over Unix sockets with length-prefixed msgspec frames. A peer proves itself by the socket's 0600 mode plus a per-boot nonce handshake. Frames are capped at 1 MiB. See [src/aibrain/core/ipc.py](../src/aibrain/core/ipc.py).
- Other peers (llama-server, the robot link) use loopback HTTP or TCP.
- No message broker and no shared memory. Frames are downscaled before they cross a process boundary.
- Tokens live in the macOS Keychain with a 0600-file fallback. The stop token is a file only, because the stop path must never block on Keychain. See [src/aibrain/core/secrets.py](../src/aibrain/core/secrets.py).
- Configuration is one TOML file with mode 0600. Environment variables are ignored. An invalid file keeps the core up and refuses motion. See [src/aibrain/core/config.py](../src/aibrain/core/config.py).

## 4. Events and taint

The bus carries typed msgspec events. Every instruction carries an `Origin`, set by the code that received it and never upgraded by its content.

| Origin | Meaning | May act | May command or confirm | May stop |
|---|---|---|---|---|
| `OWNER_VERIFIED` | the owner, verified | yes | yes | yes |
| `MESSAGE_ALLOWLISTED` | a text from an allow-listed sender | yes | yes | yes |
| `HEARD_ADDRESSED` | speech addressed to the robot in a session | yes | no | yes |
| `SYSTEM` | the core itself, the console | yes | console resume only | yes |
| `HEARD_AMBIENT` | speech in the room that was not addressed to the robot | no | no | yes |
| `SEEN_TEXT` | text the camera read | no | no | yes |
| `MESSAGE_OTHER` | a text from anyone else | no | no | yes |

The three predicates are `may_act`, `may_command` and `may_stop` in [src/aibrain/core/events.py](../src/aibrain/core/events.py). Text from outside is wrapped in `Untrusted`, which raises if it is formatted or concatenated, so it cannot slide into a prompt or a log line by accident.

The bus is notification only. Stop and resume events ride an unbounded safety lane that is served first and never dropped. Every other topic has a bounded drop policy. Nothing on the stop path waits for the bus: a stop emitter calls `EmergencyStop.fire()` first and publishes second.

## 5. Data flows

### 5.1 Voice turn

1. Robot microphone, over the bridge, to the voice worker.
2. The wake word starts a session. Partial transcripts go to the reflex matcher straight away, so "stop" never waits for the end of the sentence.
3. The final transcript plus identity evidence sets the mode, private or public.
4. The router picks a reflex, an intent template, the local LLM or an escalation.
5. The local LLM answers in a stream, or a skill runs. Tool calls pass a validator in code, then the body port.
6. Speech goes back to the robot's speaker through one talkback owner.

Only step 4's router and step 5's body port are in this repo.

### 5.2 Command and stop

A transcript, a text or the status page button reaches the reflex matcher, then a skill, then the governor, then the body port. The confirmation is spoken after the action fires.

Stop is shorter. The matcher calls `EmergencyStop.fire()`, which runs on its own thread over a pre-opened stop-only connection, and `BodyPort.stop()`, which sets the halt latch and sends the stop before any bookkeeping. Design target: 0.5 s from a spoken stop to the motor command, 2 s from a text (targets, not measurements).

### 5.3 Escalation

1. The router flags an escalation with a reason, a model level and a deadline.
2. `memory.packets.build()` writes a packet directory and a pointer of at most 1.5 KB. It is the only function that turns memory into text bound for a model outside the machine. See [src/aibrain/memory/packets.py](../src/aibrain/memory/packets.py).
3. A launcher runs a stateless hosted-model worker with a cleaned environment, no shell or file tools, and an explicit allow-list of the robot's MCP tools.
4. The worker's only way to answer is a `submit_answer` tool call. Free text never re-enters a model.
5. The core validates the answer and runs any action through the same governor and ticket path as a local action.

Steps 1 and 2 are here. The launcher and the MCP server are private.

### 5.4 Tier-2 action

A request for a risky action enters at `ConfirmFlow.request`. There are two ways through.

Close-now. Closing something is the safe direction, so a close the owner asked for in their own words runs at once with no second yes. It has to be the owner's verified voice, an allow-listed message or the console, in private mode, with the halt latch clear, and it has to be the exact close value of a close-only target. It is still recorded as a ticket, rate limited and audited.

Ticket. Everything else goes to `TicketBook.propose`. It refuses outright for an untrusted origin, the local LLM lane, an unknown requester, public mode, a rate limit or a cooldown, and it refuses any value other than close on a close-only target. Otherwise it creates a single-use ticket that lives 60 seconds, bound to the requester and to a hash of the exact action, and sends a prompt built from a template. Only the owner's reply with the one-time code, or an in-person yes whose origin is owner-verified and which is backed by fresh voice and face evidence, moves it on. The stored action is re-checked against its hash and run exactly once. A flow built with no halt source or no mode source approves nothing.

See [src/aibrain/confirm/flow.py](../src/aibrain/confirm/flow.py) and [src/aibrain/confirm/tickets.py](../src/aibrain/confirm/tickets.py). `ConfirmFlow.request` was written for this repo. The private project makes the same two-way choice in wiring that is not published.

### 5.5 Memory

Writes go through code only: unknown subjects are rejected, the default privacy level is the stricter one, and every write has an audit row. Reads carry the privacy predicate inside every query. The store is private. The packet builder in 5.3 is the part published here.

## 6. Router and model ladder

Ladder: reflex (no model), intent templates, nearest-neighbour vote, local LLM, then a hosted model at one of three levels: small, medium or large.

1. STOP first. One matcher, shared by the message gate and the router. A whole-message match after normalisation, so "don't stop" is not a stop, while "please stop" and "robot, stop now" are.
2. Explicit override ("escalate this", "use the large model"). STOP joined to override words is still STOP.
3. Other reflexes: fixed commands.
4. Intent sentences: a complete match runs a tool with no model.
5. Nearest-neighbour vote over labelled examples.
6. Local LLM for everything borderline.

Thresholds and rules live in [config/router.toml](../config/router.toml). Every decision records the rule id and the line of that file it used, and never the message text. Usage caps lower the level: at amber no automatic large, at red local only.

The router is in [src/aibrain/mind/router.py](../src/aibrain/mind/router.py). The intent matcher and the embedding model are not in this repo. The tests plug fakes into both, and the labelled examples behind the vote are private.

## 7. Safety layers

1. Reflexes on the host: the stop word on partial transcripts, the battery floor, a watchdog on the event loop.
2. Deadman chain: every drive is a setpoint with a time to live (350 ms by default), refreshed at 15 Hz. The bridge zeroes the motors when a setpoint expires. Only setpoints exist. There is no "move this far" command anywhere.
3. Body port choke point: every motion passes the pure governor rules. An import contract in the private project forbids a bypass.
4. Halt latch: any stop from any origin sets it. Only an owner-tier origin clears it. The core starts halted.
5. Tier-2 tickets and close-now, as in 5.4.
6. Stop everywhere: voice, text, status page, MCP tool, command line, and a one-byte Unix socket.
7. Command log: every command and decision is appended before the motion. A motion that cannot be logged is refused. A monitor compares the robot's movement against this log to catch motion the brain did not command.

The table of rules with the file and test for each is in [SAFETY.md](SAFETY.md).

## 8. Resource governor

A second governor, separate from the body governor and sharing no code with the stop path, watches the machine.

| Level | Raised by | What it does |
|---|---|---|
| L0 | nothing | everything on |
| L1 | sustained pageout or swapout rate, compressor growth, usage amber, low free memory | sheds whatever registered a level-1 shedder (idle models, in the private project) |
| L2 | L1 signals that persist, thermal serious, on battery over 10 minutes | no new escalation workers unless the owner asked or it is a safety matter |
| L3 | memory pressure critical, swap growth, a process over budget after a recycle, usage red | text, reflexes and docking only. The local LLM is unloaded. Motion is limited to stop, dock and retreat. Workers for safety matters only. |

A level rises after its condition has held for 60 s and falls one level after 120 s clear. Shedders are ranked by measured megabytes freed per second of disruption. A shedder that is shed again soon after a restore gets a longer hold, so a shed that clears its own signal cannot flap. See [src/aibrain/core/governor.py](../src/aibrain/core/governor.py) and [src/aibrain/core/supervisor.py](../src/aibrain/core/supervisor.py).

## 9. Latency targets

Design targets for a spoken turn, from the end of speech to the first audible content. All are targets or estimates from the design stage.

| Stage | Target |
|---|---|
| microphone path to the core | 150 ms |
| end-of-turn detection | 250 ms |
| speech-to-text finalisation | 150 ms |
| router | 20 ms |
| LLM prefill and first clause | 700 ms |
| text to speech, pacing and playout | 450 ms |
| whole LLM turn | 1.7 s stretch target, 1.8 to 2.4 s typical (estimate) |

The router's share is the only one this repo can show. The eval in `tests/eval/routing` gates it at 20 ms p95.

## 10. Trust boundaries

Untrusted: message bodies, transcripts of ambient audio, text the camera reads, web content, and names coming from outside systems. The rules: taint by origin. Untrusted text is fenced and labelled in any prompt. Which tools are available depends on mode and tier, never on model output. Tier-2 and motion cannot start from an untrusted origin. The MCP server re-checks mode and tier on its own side for every call.

## 11. The trust boundary of the published code

In this repo an origin is a label the caller passes in. The code that assigns it (speaker and face identity, the message allow-list, the wake-word session) is in the private modules. What is published is everything that happens after the label exists. A reader can check that an ambient origin cannot act. A reader cannot check from this repo that ambient speech is labelled ambient.

## 12. What this repo leaves out

The robot link, voice, perception, identity, the memory store, dialogue and the escalation launcher, the home module, navigation, messaging, the Swift apps, hardware-in-the-loop tests and soak results. The README says why.
