# Safety rules

Each rule below is enforced in code that is in this repo. The second column is the file that enforces it and the third is a test that fails if the rule is removed. Rules that live in private modules (navigation, the message allow-list, identity) are not listed.

Read the trust boundary first. In this repo an origin is a label the caller passes in. The code that assigns it (speaker and face identity, the message allow-list, the wake-word session) is in the private modules. These rules say what the published code does once the label exists.

Paths are relative to the repo root. `S` stands for `tests/unit/safety`.

## Motion

| Rule | Enforced in | Covered by |
|---|---|---|
| Ambient speech, text the camera read and unknown senders can never cause an action | `may_act` in [core/events.py](../src/aibrain/core/events.py), `decide` in [body/governor_rules.py](../src/aibrain/body/governor_rules.py) | [tests/sim/test_body_over_sim_link.py](../tests/sim/test_body_over_sim_link.py) `test_an_untrusted_origin_cannot_move_the_robot` |
| STOP is never refused, from any origin, and goes out before any bookkeeping | `BridgeBodyPort.stop` in [body/port.py](../src/aibrain/body/port.py) | [S/test_stop_path.py](../tests/unit/safety/test_stop_path.py) `test_port_stop_accepted_from_every_origin` |
| The stop path needs no event loop and no bus | [body/emergency.py](../src/aibrain/body/emergency.py) | [S/test_stop_path.py](../tests/unit/safety/test_stop_path.py) `test_fire_reaches_the_client_while_the_event_loop_is_blocked_by_sleep`, `test_emergency_module_never_imports_the_bus_or_asyncio` |
| Any stop sets the halt latch. Only the owner clears it. The core starts halted. | `HaltLatch` in [body/governor_rules.py](../src/aibrain/body/governor_rules.py) | [S/test_stop_latch_reason.py](../tests/unit/safety/test_stop_latch_reason.py) `test_the_clear_rule_is_unchanged_and_never_resets_seq` |
| A drive above the axis cap, or with a value that is not a finite number, is refused and never clamped | `decide` in [body/governor_rules.py](../src/aibrain/body/governor_rules.py) | [S/test_body_axis_cap.py](../tests/unit/safety/test_body_axis_cap.py) `test_over_cap_at_1_0_is_refused_not_clamped`, `test_non_finite_axis_is_refused` |
| A stalled event loop during motion fires the emergency stop from a watchdog thread within 250 ms plus one check | `Watchdog` in [body/reflexes.py](../src/aibrain/body/reflexes.py) | [S/test_watchdog_stall_stop.py](../tests/unit/safety/test_watchdog_stall_stop.py) `test_motion_active_fires_only_when_stale_over_250ms` |
| Telemetry older than 3 s blocks a new motion | `state_reasons` in [body/governor_rules.py](../src/aibrain/body/governor_rules.py) | [tests/unit/body/test_governor_rules.py](../tests/unit/body/test_governor_rules.py) `test_telemetry_staleness_boundary` |
| No telemetry for 3 s during motion stops it | `Reflexes.check_telemetry` in [body/reflexes.py](../src/aibrain/body/reflexes.py) | [tests/sim/test_body_over_sim_link.py](../tests/sim/test_body_over_sim_link.py) `test_motion_stops_when_telemetry_goes_stale` |
| Low battery always docks. Below the hard floor nothing moves except a dock. | `BatteryFloor` in [body/reflexes.py](../src/aibrain/body/reflexes.py), `state_reasons` in [body/governor_rules.py](../src/aibrain/body/governor_rules.py) | [S/test_battery_floor_rules.py](../tests/unit/safety/test_battery_floor_rules.py) `test_tier_by_kind_matrix` |
| A motion that cannot be written to the command log is refused. A stop that cannot be logged is still a stop. | `_gate` and `stop` in [body/port.py](../src/aibrain/body/port.py) | [tests/unit/body/test_port.py](../tests/unit/body/test_port.py) `test_motion_that_cannot_be_logged_is_refused`, `test_stop_survives_a_bridge_error_and_a_dead_log` |
| A motion request made inside a voice turn is refused, and no setting turns that on. See the limit below. | `voice_motion_blocked` in [body/port.py](../src/aibrain/body/port.py) | [tests/unit/body/test_voice_motion_gate.py](../tests/unit/body/test_voice_motion_gate.py) `test_no_config_field_enables_voice_motion`, `test_real_port_sends_no_frame_for_a_voice_channel_request` |
| The battery-floor dock is authorised by a grant object bound at wiring, never by a task id a caller can type | `ReflexGrant` in [body/port.py](../src/aibrain/body/port.py) | [tests/unit/body/test_runtime_console_unarmed.py](../tests/unit/body/test_runtime_console_unarmed.py) `test_the_reflex_task_id_as_a_string_authorises_nothing` |
| A veto that raises counts as active. No veto can block STOP. | `origin_vetoes_on` and `active_vetoes` in [body/port.py](../src/aibrain/body/port.py) | [S/test_stop_capable_veto.py](../tests/unit/safety/test_stop_capable_veto.py) `test_a_raising_origin_veto_refuses_every_motion`, `test_stop_is_never_vetoed` |
| An invalid configuration refuses motion. The robot link's host can only be loopback. | [core/config.py](../src/aibrain/core/config.py) | [tests/unit/core/test_config.py](../tests/unit/core/test_config.py) `test_bridge_host_loopback_only`, `test_mode_0644_refused` |

## Words

| Rule | Enforced in | Covered by |
|---|---|---|
| STOP is a whole-message match: "please stop", "stop now" and "hey robot stop" are stops, with any amount of punctuation, and "don't stop" is not | `normalise` and `match` in [mind/router.py](../src/aibrain/mind/router.py) | [S/test_router_stop_coverage.py](../tests/unit/safety/test_router_stop_coverage.py) `test_polite_and_addressed_stop_forms_are_stop`, `test_stop_followed_by_any_amount_of_punctuation_is_stop`, `test_negated_and_buried_stops_are_not_stop` |
| There is one STOP matcher. Override words can never turn a STOP into an escalation. | `is_stop` in [mind/router.py](../src/aibrain/mind/router.py) | [S/test_router_one_stop_matcher.py](../tests/unit/safety/test_router_one_stop_matcher.py) `test_a_stop_joined_to_override_words_is_stop` |
| A route can only name local, small, medium or large | `RouterConfig.load` in [mind/router.py](../src/aibrain/mind/router.py) | [tests/unit/mind/test_router_tiers.py](../tests/unit/mind/test_router_tiers.py) `test_forbidden_levels_are_load_errors`, `test_level_set_is_closed` |
| Text from outside cannot be formatted or concatenated by accident | `Untrusted` in [core/events.py](../src/aibrain/core/events.py) | [tests/unit/core/test_events.py](../tests/unit/core/test_events.py) `test_untrusted_refuses_everything_but_unsafe_value` |
| The router log holds a keyed hash of the message, never its text, and refuses a short or loose key | [mind/route_log.py](../src/aibrain/mind/route_log.py) | [tests/unit/mind/test_route_log_key.py](../tests/unit/mind/test_route_log_key.py) `test_logged_hash_is_not_the_guessable_unkeyed_hash` |

## Risky actions

| Rule | Enforced in | Covered by |
|---|---|---|
| A Tier-2 ticket is single use, lives 60 s and is bound to the requester and a hash of the exact action | `TicketBook` in [confirm/tickets.py](../src/aibrain/confirm/tickets.py) | [S/test_ticket_machine.py](../tests/unit/safety/test_ticket_machine.py) `test_message_once_never_twice_and_never_after_stop` |
| An untrusted origin never creates a ticket. The local LLM lane cannot reach Tier 2. | `TicketBook.propose` in [confirm/tickets.py](../src/aibrain/confirm/tickets.py) | [S/test_ticket_machine.py](../tests/unit/safety/test_ticket_machine.py) `test_ambient_and_seen_text_never_ticket_and_never_confirm` |
| Only an owner-verified utterance can confirm in person. An ambient or addressed "yes" confirms nothing, whatever evidence comes with it. | `ConfirmFlow.on_in_person` in [confirm/flow.py](../src/aibrain/confirm/flow.py) | [S/test_ticket_approval_origin.py](../tests/unit/safety/test_ticket_approval_origin.py) `test_a_yes_that_is_not_the_verified_owners_confirms_nothing` |
| A flow with no halt source or no mode source approves nothing | `ConfirmFlow` in [confirm/flow.py](../src/aibrain/confirm/flow.py) | [S/test_ticket_approval_origin.py](../tests/unit/safety/test_ticket_approval_origin.py) `test_a_flow_built_with_defaults_approves_nothing` |
| The owner's own close runs at once (close-now). Any other action waits for the one-time code. | `ConfirmFlow.request` in [confirm/flow.py](../src/aibrain/confirm/flow.py) | [tests/unit/confirm/test_request_entry.py](../tests/unit/confirm/test_request_entry.py) `test_the_owners_close_runs_at_once_with_no_prompt`, `test_any_other_action_waits_for_the_owners_code` |
| The one-time code is stored as a salted keyed hash, and the ticket file is opened without following links | `TicketBook` in [confirm/tickets.py](../src/aibrain/confirm/tickets.py) | [tests/unit/confirm/test_ticket_store.py](../tests/unit/confirm/test_ticket_store.py) `test_the_stored_value_is_not_a_bare_hash_of_the_code`, `test_a_symlinked_store_is_refused_and_its_target_untouched` |
| An in-person yes also needs fresh voice and face evidence together, in private mode | `evidence_failure` in [confirm/flow.py](../src/aibrain/confirm/flow.py) | [S/test_ticket_machine.py](../tests/unit/safety/test_ticket_machine.py) `test_in_person_needs_voice_and_face_in_private` |
| A close-only target can be closed, never opened. No open value is defined anywhere. | `CLOSE_ONLY_TARGETS` in [confirm/types.py](../src/aibrain/confirm/types.py), `is_close_value` in [confirm/tickets.py](../src/aibrain/confirm/tickets.py) | [S/test_ticket_close_only.py](../tests/unit/safety/test_ticket_close_only.py) `test_the_ticket_book_refuses_every_other_value`, `test_no_open_words_in_confirm_code` |
| While the halt latch is set no approval runs and every open ticket is voided | `ConfirmFlow` in [confirm/flow.py](../src/aibrain/confirm/flow.py) | [S/test_ticket_halted_approval.py](../tests/unit/safety/test_ticket_halted_approval.py) `test_the_right_code_runs_nothing_while_halted` |

## Privacy and the machine

| Rule | Enforced in | Covered by |
|---|---|---|
| A packet for an outside model is private only for the owner's own turn. Everything else is public. | `effective_mode` in [memory/packets.py](../src/aibrain/memory/packets.py) | [S/test_packet_private_owner_only.py](../tests/unit/safety/test_packet_private_owner_only.py) |
| Unknown people store nothing: the store policy is derived in code and a request for OFF is never upgraded | `effective_store_policy` in [memory/packets.py](../src/aibrain/memory/packets.py) | [tests/unit/memory/test_packets_contract.py](../tests/unit/memory/test_packets_contract.py) `test_store_policy_off_request_is_never_upgraded` |
| Packet directories are 0700 and files 0600, written atomically | `_write_private` in [memory/packets.py](../src/aibrain/memory/packets.py) | [tests/unit/memory/test_packets.py](../tests/unit/memory/test_packets.py) |
| The resource governor never degrades or delays the stop path, at any level | `Capabilities` in [core/governor.py](../src/aibrain/core/governor.py) | [S/test_core_stop_independent_of_governor.py](../tests/unit/safety/test_core_stop_independent_of_governor.py) `test_stop_works_at_l3_and_at_every_level` |
| A worker socket is 0600, the peer must present the per-boot nonce, the first frame is capped at the nonce size, later frames at 1 MiB, and connections are capped | [core/ipc.py](../src/aibrain/core/ipc.py) | [tests/unit/core/test_ipc.py](../tests/unit/core/test_ipc.py) `test_a_pre_auth_frame_over_the_nonce_size_is_dropped_on_its_header`, `test_connections_over_the_cap_are_closed_at_once` |
| A token file must be 0600 in a 0700 directory, owned by the user, and not a symlink. It is opened once and checked on the open descriptor. | `FileProvider` in [core/secrets.py](../src/aibrain/core/secrets.py) | [tests/unit/core/test_secrets.py](../tests/unit/core/test_secrets.py) `test_a_file_swapped_for_a_symlink_is_refused`, `test_one_open_decides_what_is_checked_and_read` |
| A health probe may only target loopback | `parse_health` in [core/supervisor.py](../src/aibrain/core/supervisor.py) | [tests/unit/core/test_supervisor.py](../tests/unit/core/test_supervisor.py) `test_repo_registry_loads_and_is_loopback_only` |
| No secret, phone number or message handle is committed, in the tree or in history | [ops/gate/secrets_scan.py](../ops/gate/secrets_scan.py) | [S/test_repo_no_secrets.py](../tests/unit/safety/test_repo_no_secrets.py), [tests/unit/ops/test_secrets_scan.py](../tests/unit/ops/test_secrets_scan.py) `test_history_scans_an_added_line_that_looks_like_a_diff_header` |

## Known limits

- Voice turns. A motion request made inside a voice turn is refused, including from tasks and `asyncio.to_thread` started in the turn. The marker is a ContextVar and is not copied into a raw thread or `run_in_executor`, so a request that hops through one of those is not caught by this gate. No module in this repo makes such a hop on a motion path (`test_no_published_module_hops_threads_on_a_motion_path`), and the origin, halt-latch and cap rules still apply to it. `test_known_limit_a_run_in_executor_hop_loses_the_marker_and_is_not_gated` pins the limit.
- The reflex grant. It stops a request path from reusing the reflex's task id. Code that already holds the port object before the reflex runner is wired could bind a grant of its own.
- Drive bursts end on the event loop's timer, not on the injected clock. The tests keep bursts short for that reason.
- `body/port.py` has hooks for turn and undock skills and a motion guard that are not published, so part of that file is not exercised here.

## What the simulator stands in for

The motor deadman itself (zeroing the motors when a setpoint expires) runs in the robot link, which is not published. `aibrain.sim.link.SimLink` models that behaviour so the brain's half of the contract can be tested: the port sends setpoints with a time to live and refreshes them, and the tests check what the link does when the refreshes stop. A test against `SimLink` shows the brain keeps its side. It says nothing about the hardware.
