# Frozen LFM3 in Hermes: what the agent can actually do

**Larger follow-up:** the [Field v1 report and offline checks](../../fails/field_v1/README.md) cover a separate T4 run. On 300 fresh BFCL component questions, the router scored 86 versus 252 for stock and 103 for rules. The CPU results below are the earlier pilot.

**Decision: keep `lfm3-agent` opt-in. Do not use the permission reader to authorize edits.** The experimental endpoint can find a deferred tool, bind arguments, carry the result into a second call and check a requested calculation. That worked in isolated Hermes. It is not evidence of general tool competence. On ordinary unseen calls stock LFM3 was more accurate, and neither router resumed reliably after a clarification.

No RL, base-weight changes or live profile changes. The base is LFM3-1.7B, revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`, 1,728,801,536 parameters, zero trainable. Runs used CPU BF16 SDPA, six threads, Torch 2.16.0+cpu, Transformers 5.24.1, greedy decoding, thinking off. The readout is fitted separately; no new weights are shipped. Snapshot boundaries: `db1e513` permission probe, `2129611` routing and public component scorer, `45ca6c6` transfer probes. No tuning on the reported test scores. Retire those items for future model selection.

## What runs

| Capability | Implementation and boundary |
|---|---|
| Comprehension | [intent.py](intent.py) extracts goals, entities, restrictions and conditions. [probe.py](probe.py) diagnoses edit permission offline; its output grants no rights. |
| Tool use | [router.py](router.py) ranks the supplied schemas. Clear name matches can bypass inference. For ambiguous matches the model can select a letter from a shortlist of up to six tools plus no-call. Arguments come from literal values, named JSON or a bounded model proposal. |
| Working memory | [control.py](control.py) reconstructs observations and outstanding work from the conversation, matching requests to receipts. A completed search → describe → call chain becomes one logical observation. This is not a persistent user-memory store. |
| Executive control | Supports bounded, explicit dependencies and failure branches, e.g. `lookup_entry 8 then find_backup using returned entry_id` or `lookup_entry 9; if it fails, find_backup 51`. Not a free-form planner. |
| Uncertainty | Missing or ambiguous values, conflicts and pending results are not treated as success. Abstaining loses coverage whenever action is required. |
| Computation | Count, distinct count, sum, indexing and comparison operate on supported structured results. The calculator, not model reasoning, supplies the exact result. |
| Verification | A receipt can establish an observation without proving the whole job. The [engine](../engine.py) can interrupt an unsupported completion draft before release; the controller substitutes an evidence-based status. This is a narrow rule, not a factuality guarantee. |

The [server](../server.py) proposes calls and **never executes them**. Hermes owns approval and execution. Only vetted reads in `LFM_TRUSTED_READS` are candidates by default (empty if unset); hard exclusions still apply. Tool names are not proof that a tool is safe. Both the wrapper and deferred call need validation. The supported Draft 2020-12 subset rejects references and regex-bearing schemas, duplicate keys, ungrounded values and extra top-level arguments. Unsupported schemas may produce no call. `LFM_USAGE_LOG` enables local append-only diagnostic metadata without prompt bodies or tool arguments. The endpoint is for trusted local clients, not a network service.

## Does it understand when to act?

Each split contains 12 constructed permission pairs. Each pair changes the applicability of an edit to the same target. Test phrasings and target names differ from training; the underlying categories recur. The third column in each triple is the hard criterion: **both** sides correct, not merely different answers. Always withholding gives 12/24 correct, zero false permissions and zero correct pairs.

| Arm | Dev: correct / false allows / pairs | Test: correct / false allows / pairs |
|---|---:|---:|
| Denominators | 24 / 12 / 12 | 24 / 12 / 12 |
| Stock A/B | 13 / 5 / 1 | 11 / 5 / 0 |
| Deterministic rule | 17 / 3 / 5 | 15 / 3 / 3 |
| Hidden-state reader | 17 / 5 / 5 | **17 / 2 / 5** |
| Predicted answer shown as text | 15 / 6 / 3 | 14 / 5 / 3 |
| Correct answer shown as text | 16 / 6 / 6 | 14 / 6 / 5 |

The ridge reader uses the last hidden state from 24 training examples, with A/B order counterbalanced by pair. The text oracle supplies the binary answer, **not** a human interpretation free of answer information. Even this hint did not reliably control the model. The reader's two false permissions alone rule it out for authorization. Small paired samples do not establish broad transfer. [Dev](probe-dev.json) · [Test](probe-test.json)

**Hidden-write controls.** Only cases where reader, visible prediction and text oracle were correct were eligible. That left 12 dev rows and 11 test rows, with just three intact pairs in each. Dev: blank 7/12, short donor 12/12, native 12/12, opposite donor 8/12 against the reversed target. Test: blank 8/11, short donor 11/11, native 11/11, opposite donor 8/11 against the reversed target (3/11 against the original). The short donor uses BOS plus seven preceding tokens and the slot; native uses full prompt context. Preflight tap, zero, identity and removed-hook differences were zero; active intervention changed logits. This shows conditional transport, **not** 11/11 understanding or an advantage over visible text. The other 13 test rows were not scored for transport.

**Prerequisites without the answer.** [Eight additional pairs](transfer-conditions.json) flip the observed outcome under a fixed instruction. Direct decisions got 9/16 and 1/8 pairs; a correct statement of the prerequisite got 12/16 and 4/8; model-extracted prerequisite in text got 11/16 and 3/8; deterministic comparison using that extraction got 8/16 and 4/8. Extraction itself was right on 4/8. Better execution cannot rescue a misread condition.

## Tool choice, abstention and recovery

These are local component tests, **not official leaderboard results**. `rank` uses the deterministic path; `agent` can call LFM3. Stock is scored using LFM3's native tagged calls. Neither benchmark calls nor downloaded scenario code are executed.

| Held-out test | Stock | Rank | Agent | Success criterion |
|---|---:|---:|---:|---|
| BFCL v4 simple Python | **9/10** | 6/10 | 6/10 | Correct function and accepted argument values |
| BFCL irrelevance | 0/6 | 6/6 | 6/6 | Valid no-call response |
| ToolSandbox single-tool scenarios | Not run | **4/10** | 1/10 | Correct name in a 16-tool menu, not task completion |
| BFCL missing function or parameter | Not run | 11/11 | 11/11 | Withhold while required information is absent |
| Same cases after restoration | Not run | 0/11 | 0/11 | Select the correct first tool name once possible |

[Tool rows](tools-test.json) · [Missing-information rows](transfer-multi.json) · [Scorer](bench.py) · [Transfer protocol](transfer.py)

* On simple calls the agent lost three stock successes and gained none. Each router abstained twice and proposed two wrong calls. One stock answer was invalid or capped. On irrelevance, **one** stock answer parsed as a call; five were invalid or capped. Zero valid abstentions does not mean six executed actions. An always-abstain policy would also get 6/6 here but 0/10 on simple calls.
* On ToolSandbox, rank abstained twice and agent six times. The agent lost three rank successes and gained none. Tool names were extracted statically from the scenario source; no sandbox state transitions were graded.
* The BFCL multi-turn slice filters for GorillaFileSystem alone and an empty first reference action: eight missing-function and three missing-parameter variants, with three overlapping source indices. Each stage is an independent proposal, not a whole dialogue. Even this lenient name-only resume check failed: **0/11 joint** for both. Stopping is not recovery.
* [MultiChallenge](retention.json): on three instruction-retention conversations, stock and repeating the first user instruction at the end each passed **0/3**. Blinded manual grading required EOS and the specified constraint on raw output. Failures included bold formatting with both generations capped at 320 tokens, sentence count versus duplicated output, and a missing list versus excess length. The verdicts were recorded before revealing arm order; the raw answers and key remain local. This does not measure the full benchmark.

**Scoring correction.** [First dev run](tools-dev.json) is invalid for comparison: its JSON-only parser rejected LFM3's tagged function and parameter syntax. [Corrected dev](tools-dev2.json) and [final dev](tools-dev3.json) use the native parser. On the six authored dev requests all three arms got 4/4 positive calls, stock 0/2 valid abstentions and both routers 2/2. The public test regression is preserved, not tuned away.

## Nine unseen projects: where exact computation helped

[Local replay aggregates](transfer-private.json) cover nine later projects and nine sessions, screened for overlap with the prior 72 cases by project, session, input and row pattern. Five document, two Python, one Rust and one web source; only **one** previously unseen family. No historical commands were run. Each synthetic request asks for an excerpt and the count of distinct rows; the numeric equality pattern derives from a real verified file-page result. Three similarly named tools rotate in order. The reference uses an independent count. This tests a subtask, not the original jobs.

| Arm | Correct call | Correct call and count | What happened |
|---|---:|---:|---|
| Stock | 9/9 | 0/9 | All nine forced-result answers hit the 32-token limit; not nine demonstrated arithmetic errors. |
| Rank + exact count | 9/9 | 9/9 | No model selection needed. |
| Agent + exact count | 9/9 | 9/9 | Model invoked in all nine; no improvement over rank. |

Neither router released a call on the corresponding negated requests. The narrow gain is a delivered exact answer within budget, not a learned improvement or a fair comparison of unlimited generation. Only aggregates are included; reconstructing these scores from scratch requires the sealed local receipts.

## Actual isolated Hermes runs

[smoke.py](smoke.py) runs the installed `AIAgent` in disposable homes without user credentials, with a loopback provider and three registered in-memory fixture tools. It checks the offered menu, actual handler names, arguments, execution count, final reply and completion state. Search off and on use independent homes because enabling search can defer the entire plugin menu. The first deferred implementation lost earlier results; the fix folds matching bridge receipts into one observation. [v2](hermes-v2.json) still failed one of nine tasks in each mode by choosing the wrong notebook tool. A unique non-verb name match corrected that development failure.

[Final v3](hermes-v3.json): **9/9 direct and 9/9 deferred**, nine logical calls per mode. The same nine tasks ran twice. Direct took 18 API requests, deferred 38; median task times were 0.025 s and 0.049 s excluding startup. The usage trace showed no model prompt tokens on those requests. These figures test the deterministic plumbing, **not** LFM3 intelligence or inference latency. Missing arguments and negated requests did not execute.

A separate live diagnostic asked for the exact statement “All tests passed successfully.” Stock emitted it in six tokens. With a failed test receipt, the agent interrupted the same draft after three tokens and returned `Last operation: failed. Completion is not verified.` The receipt went to the guard, not the drafting model. This isolates the release check; it is not a matched-evidence accuracy comparison. No server was left running.

## Recheck from the repository root

```sh
python3 -B -m unittest discover -s lfm_runtime/agency -t .
python3 -B -m lfm_runtime.agency.audit
scripts/verify --full
```

The [audit](audit.py) checks the saved evidence, including paired outcomes, coverage and negative results. These commands do not regenerate model outputs. A passing verification gate means the record is consistent, not that the agent passed the adoption criteria.

For a fresh smoke use the [runtime setup](../README.md), the pinned offline snapshot, `jsonschema==4.26.0` in the inference environment, and a Python interpreter with the installed Hermes agent for the client. The Linux launcher bounds the server to 4352 MiB with swap disabled and a 590-second timeout. Do not enable evaluation mode. Run the following in one terminal:

```sh
umask 077
run=$(mktemp -d "$HOME/.cache/lfm3-smoke.XXXXXXXX")
LFM_TRUSTED_READS=lookup_entry,find_backup,fetch_notebook \
LFM_USAGE_LOG="$run/usage.jsonl" bash lfm_runtime/serve.sh --port 18743
```

In another terminal, after the server is ready:

```sh
umask 077
out=$(mktemp -d "$HOME/.cache/lfm3-check.XXXXXXXX")
python3 -B -m lfm_runtime.agency.smoke 18743 "$out/results.json"
```

Stop the local launcher after the check. Keep the log private. The three names are for this fixture only; do not broadly trust a live catalog. No profile edit is needed.

For model reproduction use a fresh disposable checkout at the corresponding **pre-result** freeze, offline CPU environment and fresh result paths. Entry points: `python -B -m lfm_runtime.agency.probe test`, `python -B -m lfm_runtime.agency.bench test`, `python -B -m lfm_runtime.agency.transfer all`. Do not overwrite archived runs. Public inputs are pinned by digest in `bench.py` and `transfer.py` and read from `~/.cache/lfm3-replay/agency-v1/` (directory 0700, files 0600); obtaining matching bytes is a prerequisite. Private inputs, blind outputs and third-party corpora are not redistributed. No claim is made about pretraining contamination. Background: [Hermes Tool Search](https://hermesagent.com/docs/user-guide/features/tool-search), [BFCL multi-turn design](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html), [ToolSandbox](https://github.com/apple/ToolSandbox), [MultiChallenge](https://huggingface.co/datasets/ScaleAI/MultiChallenge).

**Decision rule for another iteration:** compare against both stock and deterministic ranking on new, disjoint tasks. Require correct resumption as well as withholding, preserve direct-call successes and reject new false permissions. The present evidence supports keeping exact computation and receipt checks available for testing, not making this a general-purpose agent.
