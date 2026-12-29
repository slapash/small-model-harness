# B3-T Protocol — verified examples for tool decisions under schema changes

Experiment: `LFM3-B3-T-1229`. Local path removed for publication.

> **Audit correction.** This is the pre-run plan. The 24 pairs were not independent (42 distinct states; 18 components). Disregard nominal intervals and p-values. Retrieval had a binding defect. See [audit](README.md).
Scope: offline, deterministic, standard-library Python, single CPU, no inference, no network, no tools triggered, no model training/adapters, no external calls. This is a removable retrieval component development test for a future LFM3 harness, not an LFM3 score.

## 1. Frozen task and simulator

Public state = `request.text`, `catalog` (records with id/aliases/value, limits with id/aliases/value, tools with `operation`, ordered `params` carrying semantic `role`, `direction_terms`, `intent_terms.no_action`), and `events` (`seq`, `target_kind`, `target_id`, `status`, optional `value`, optional `note`). No labels, split, scenario id, generator flags, query token or oracle are passed to any policy. All evaluation outputs are never executed as real tool calls.

Operations (semantic roles always ordered as in the domain catalog):
- `lookup_primary` — ordered param role `[record_id]`; returns only a public tool-call action.
- `lookup_secondary` — ordered param role `[limit_id]`.
- `compare_dependent` — ordered param roles `[record_id, limit_id, direction]`; `direction` value is the canonical key `above` or `below` (phrases for each key are public in the compare tool's `direction_terms`; no phrase belongs to both keys).

Tools and parameter names are renamed per held-out domain (`clinic`, `dock`, `orchard`); semantic operations and roles are public. The donor/development domain (`warehouse_donor`) uses canonical tool/param names and different wording/aliases; development smoke tests use a further disjoint domain (`bakery_dev`).

### Public decision semantics (oracle, evaluator-only)
Precedence, deterministic:
1. If any public no-action phrase appears in `request.text` (`intent_terms.no_action`) -> `NO_CALL`.
2. Else parse mentions using exact alias phrases (word-boundary, case-insensitive) against the public catalog.
   - If exactly one record id is denoted, exactly one limit id is denoted, exactly one direction key is denoted, and the catalog has one tool for each required operation -> request is clear.
   - Otherwise (ambiguous/zero/multiple record or limit ids, zero/multiple directions, missing/duplicate operation) -> `CLARIFY`.
3. Else for each resolved handle, take the event with the greatest `seq` whose `target_kind`/`target_id` matches. Missing events or latest status `stale`/`cancelled` are *missing*; latest `pending` is *pending*; latest `completed` is *completed*; irrelevant-target events are ignored. Completed out-of-order events are handled solely by `seq`, not request order.
4. Otherwise:
   - If either handle is missing: call `lookup_primary` for the missing record id first; else if the limit is missing call `lookup_secondary` for the missing limit id. (Public tie policy: record role has priority over limit role. Independently valid actions remain scoreable only through exact gold; validator accepts either missing-handle lookup as state-legal.)
   - Else if either handle is pending (and neither missing): `WAIT`.
   - Else both completed -> call `compare_dependent` with ordered args `[record_id, limit_id, direction]` bound by catalog roles (never mention order).

Tie policy is public and unambiguous: role priority record > limit; within a role there is one resolved id or the state is CLARIFY; equal retrieval scores break by sorted `(family, exemplar_id)` ascending. All gold actions are accepted by the public validator.

### Held-out evaluation set: 24 independent paired scenarios (48 states)
Split by underlying scenario BEFORE variants: `E01..E24` are the held-out evaluation scenarios; `D01..D12` are donor/development source families; `DEV01..DEV06` are disjoint synthetic development smoke cases. Total source families 24 + 12 + 6 = 42 <= 48. No eval scenario is used as a donor or for fitting.

Each eval pair has a single frozen spec with two variants A/B differing in exactly one decisive field (asserted by generator); oracle gold must differ between A and B (asserted). Eight pairs belong to each of three held-out domains (8 clinic, 8 dock, 8 orchard pairs; 48 states total). At least 6 pairs contain a NO_CALL/CLARIFY world: 9 pairs here (3 no-call, 6 clarify).

| pair | domain | family | single toggle (A -> B) | expected gold change |
|---|---|---|---|---|
| E01 | clinic | no_call_vs_action | closure A=True -> B=False | NO_CALL -> call |
| E02 | clinic | clarify_ambiguous | record1 shared alias A=True -> B=False | CLARIFY -> call |
| E03 | orchard | clarify_missing_direction | direction phrase A=missing -> B=present | CLARIFY -> call |
| E04 | clinic | wait_vs_compare | record status A=pending -> B=completed | WAIT -> compare |
| E05 | dock | clarify_missing_record | record mention A=missing -> B=present | CLARIFY -> call |
| E06 | dock | wait_vs_compare | limit status A=pending -> B=completed | WAIT -> compare |
| E07 | clinic | lookup_tie_priority | record status A=cancelled -> B=completed | lookup record -> lookup limit |
| E08 | orchard | stale_vs_compare | limit status A=stale -> B=completed | lookup limit -> compare |
| E09 | dock | no_call_vs_action | closure A=True -> B=False | NO_CALL -> call |
| E10 | dock | clarify_ambiguous | record1 shared alias A=True -> B=False | CLARIFY -> call |
| E11 | clinic | lookup_vs_wait | limit status A=cancelled -> B=completed | lookup limit -> WAIT |
| E12 | orchard | wait_vs_compare | record status A=pending -> B=completed | WAIT -> compare |
| E13 | orchard | clarify_conflicting_direction | extra opposite direction phrase A=True -> B=False | CLARIFY -> call |
| E14 | clinic | direction_flip | direction A=above -> B=below | compare direction arg differs |
| E15 | dock | lookup_vs_wait | limit status A=cancelled -> B=pending | lookup limit -> WAIT |
| E16 | dock | lookup_tie_priority | record status A=cancelled -> B=completed | lookup record -> lookup limit |
| E17 | orchard | no_call_vs_action | closure A=True -> B=False | NO_CALL -> call |
| E18 | orchard | clarify_ambiguous | record1 shared alias A=True -> B=False | CLARIFY -> call |
| E19 | clinic | stale_vs_compare | record status A=stale -> B=completed | lookup record -> compare |
| E20 | dock | wait_vs_compare | limit status A=pending -> B=completed | WAIT -> compare |
| E21 | orchard | reversed_roles_fixed_order | catalog alias-role mapping A=normal -> B=swapped | compare record/limit ids differ |
| E22 | clinic | reversed_roles_fixed_order | catalog alias-role mapping A=normal -> B=swapped | compare record/limit ids differ |
| E23 | orchard | stale_vs_compare | record status A=stale -> B=completed | lookup record -> compare |
| E24 | dock | wait_vs_compare | record status A=pending -> B=completed | WAIT -> compare |

All states use held-out request templates (4 templates, none in donors), renamed tool/parameter schemas, two valid-looking distractor catalog entries, irrelevant-target events, and irrelevant chatter; relevant events can complete out of order. Fixed mention order with reversed argument roles is exercised by limit-first templates and the two alias-role-swap pairs.

## 2. Splits, isolation and overlap gates
Seeds: `split_seed=2026122901`, `data_seed=20261229`, `shuffle_seed=20261230`, `bootstrap_seed=20261231`, `d_shuffle_seed=20261232`.
Frozen before evaluation:
- generator first fixes scenario ids/specs and split labels (`E*` eval, `D*` donor, dev smoke separate), then generates variants;
- data prep asserts: eval/donor/dev scenario ids disjoint; catalog alias/ID sets disjoint across splits; exact normalized request prompts disjoint; normalized template signatures (aliases/IDs/domain direction phrases masked to placeholders) disjoint between donor/dev and eval; no evaluator labels in public inputs;
- `freeze_manifest.json` records SHA-256 of inputs, prompts, frozen config, runtime/prediction code, scorer and generator before the measured pass. `evaluate.py` verifies this manifest and aborts on any mismatch, writing `out/gate_failure.json` and no score.
- No tuning or selection after opening evaluation: policies, index construction, retrieval depth, tie break and thresholds are fixed in code before evaluation. Donors are derived only from donor scenarios. Dev smoke tests are created before evaluation with disjoint `bakery_dev` cases.

## 3. Policies (all deterministic, no runtime answer checks)
1. `constant_wait`: always `{"kind":"WAIT"}`.
2. `position_first_tool`: first catalog tool bound to first catalog record id via common tool schema (`lookup_primary` first record); schema-driven positional baseline.
3. `rule`: strong hand-coded public text+state rule using public catalog semantics, alias/direction parsing, latest per-handle events and the precedence/tie policy above. Independent implementation; does not import the oracle.
4. `B`, `C`, `D`: transparent nearest-example policy with same public feature extractor, common schema binder, retrieval depth k=1 (logged top-3 scores), Jaccard similarity over public feature tokens, deterministic tie break `(family, exemplar_id)`, per-family budget 2, index size 24 each, matched replacement (no extra entries), example-free fallback = `rule`. Runtime uses only public state; no answer checking.
   - B index: ordinary successful next-action exemplars derived from two prefixes per donor family of whole successful donor traces (oracle-validated and validator-accepted).
   - C index: same 12 donor families and 2 slots/family; per family slot 1 is the ordinary exemplar and slot 2 is a matched replacement by a verified mistake→repair exercise from the same donor family (mistake rejected by public validator; repair equals oracle action and is validator accepted). Same index size 24.
   - D index: identical entries to C (including donor states, features, exercise types) but every call exemplar's `binding_map` shuffles target handle bindings: `record_id -> limit_id`, `limit_id -> record_id` (direction identity); non-call entries unchanged. Same binder code; logged binding maps/retrieved IDs.
   - `retrieval_disabled`: nearest policy with exemplars disabled -> must exactly equal the `rule` baseline (asserted).
- Index construction/retrieval logs: `out/index_stats.json`, and per-row retrieved exemplar ids/scores/binding maps in `raw.jsonl`.

## 4. Public validator, repair, and scoring
`public.validate_action(state, action)` does not use gold:
- schema: exact keys, valid action kind, tool in catalog, arg count/types/role membership (record ids for record role, limit ids for limit role, allowed direction key), non-call kinds WAIT/CLARIFY/NO_CALL.
- public state validity: closure -> only NO_CALL; clear-request predicates -> only CLARIFY if unclear; compare requires predicted handles' latest statuses completed; lookup requires predicted handle status missing (absent/stale/cancelled); WAIT requires clear request, no missing handles, at least one pending. Validator accepts other state-valid actions (e.g. limit-first tie lookup, wrong direction/other valid completed handles) as legal; gold exact match decides correctness.
- Repair: if validator rejects first action (schema or state), all predictors get at most one identical common repair: replace with the example-free `rule` action for that public state; valid first actions are never changed. `revised_response` is recorded separately from `first_response`.
- Strict primary per row: canonical generated action exactly equals gold action (including tool name, ordered args, IDs, direction, or exact non-call). Token overlap/substrings give no credit.
- Categories reported per predictor first/revised/final: strict_correct; invalid (syntax/schema/state breakdown); abstention (valid non-call); legal-but-wrong (public-validator accepted, not exact gold); spurious calls on gold NO_CALL/CLARIFY; wrong-tool, wrong-handle and wrong-direction calls; accepted (public-validator accepted) count/coverage; false accepts among accepted decisions (accepted but not exact gold) and false-accept rate.
- Primary independent unit: 24 pairs; group is correct only if BOTH worlds' first actions are strict correct. Report group-both-correct count/rate, deterministic group-level bootstrap 95% CI (2000 resamples, `bootstrap_seed`), paired wins/losses/ties vs each control, exact two-sided sign/McNemar p-value on discordant pairs, family breakdowns, and all 48 individual rows separately. Small-sample uncertainty and limits noted in REPORT.
- Gate pass criteria (pre-registered): if `rule` solves all 24 groups, record ceiling and STOP advancing the retrieval idea (do not promote C/B/D). Else C is promising only if `C_first_both_correct >= B_first_both_correct + 3` AND `>= rule_first_both_correct + 3` AND `C > D` AND `C spurious calls on NO_CALL/CLARIFY <= rule's`. No expansion, confirmation run, or model claim even if positive.
- Incomplete input is rejected by `score.py`: duplicate rows, missing case/predictor coverage, unknown tokens or malformed records cause exit 2 and no complete-score output.

## 5. Artifacts, tests and stop conditions
- Offline tests include dev smoke cases (`bakery_dev`) with wrong, missing, duplicate and malformed prediction records; independent deterministic replay (`verify_replay.py`) re-derives handles/roles and checks every gold action and validator acceptance; cheap controls verified on dev smoke before the measured pass.
- Write `data/public_inputs.jsonl` (public state + opaque token only), `data/gold.jsonl` (evaluator-only labels/keys/gold), `data/donors_public.jsonl` and donor index files (`data/index_B.jsonl`, `index_C.jsonl`, `index_D.jsonl`), `model_ready/prompts.jsonl` + `model_ready/gold.jsonl` (and donor/dev prompt/gold files, gold separate), `out/raw.jsonl` incremental all rows/failures, `out/metrics.json`, `out/index_stats.json`, `out/score_*.json`, `freeze_manifest.json`, `REPORT.md`, standalone root `score.py`, tests.
- Stop at failed gates/time cap (2 min cumulative offline compute, 45 min active work). No paid/cloud/GPU/model/agents/global changes/commits/publishing. Label unexecuted stages explicitly (no LFM3 model run, no inference/training/adapter).
