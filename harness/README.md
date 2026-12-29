# Does assistance improve the final answer?

**No measurable gain on this pilot.** With the same frozen LFM3-1.7B and room to finish, plain Pi, assisted Pi and Hermes solved the same five of six development tasks. All missed `streaks`. The public example passed on that task. A green example is not a proof that a query implements its specification.

## What changed between runs

A 65,536-token context did not guarantee room for the answer: the first client imposed a separate 2,048-token output ceiling. Thinking used that allowance. In the original comparison 23 of 24 main generations hit the ceiling without a usable final answer. Streaming three SQL generations did not rescue them. Treat this as a measurement failure, not a baseline for claiming an improvement. These cutoff counts come from the original run logs; [the published client grades](clients.json) cover the corrected run and the solver comparison.

For the retest, `remaining-context-v1` budgets the remaining window after the templated prompt and a one-token reserve. Thinking is on, without a separate reasoning cap; context shifting is off. All twelve main generations stopped normally. The difference between *finishing* and *being right* is particularly visible on the fifth task.

| Task | Pi draft tokens | Hermes tokens | Independent grade, both |
|---|---:|---:|---|
| Invoices | 2,473 | 2,434 | pass |
| Schedule 1 | 5,262 | 8,352 | pass |
| Revisions | 2,323 | 8,169 | pass |
| Schedule 2 | 10,463 | 5,110 | pass |
| Streaks | 29,973 | 21,034 | fail |
| Schedule 3 | 14,921 | 9,191 | pass |

Tokens include thinking, not prompts or reviewer calls. This is one run on six development tasks, with different client prompts. It cannot rank clients or establish equivalence.

## What the comparison isolates

Pi SDK 1.12.0 and Hermes Agent 1.1.2 (`d8778557d325`) used the same LFM3-1.7B QAD Q4_0, greedy decoding, seed 17 and llama.cpp `7635c1fd`. Model file SHA-256: `43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452`. Each task has one Pi draft shared by five policies, plus a separate Hermes generation. These are not 36 independent attempts.

| Policy | What can change the draft? | Solved |
|---|---|---:|
| Plain | Nothing | 5/6 |
| Check | A failed public check triggers targeted feedback | 5/6 |
| Assisted | Check, then optional LFM2.5 review of sample-valid SQL | 5/6 |
| Generic retry | Reconsider without the specific diagnosis on the same triggers | 5/6 |
| Routed | Allow a deterministic solver to replace a failed schedule | 5/6 |
| Hermes | Separate client, no Pi intervention | 5/6 |

The predeclared test required assistance to beat both plain and generic retry without losing a previously correct task. It **failed**: no fixes and no regressions. Generic retry shares the review trigger, so compare assisted against **check** to isolate the reviewer. On the three SQL tasks it raised no issues, including on the wrong answer. No retry was tested on that miss. [Matched examples](review.md) show why the reviewer should not be trusted simply because it agreed.

## When to skip generation

The schedule inputs already specify the whole problem. A separate solver-first path searched the constraints and checked the returned order independently. It solved **3/3** schedules in about **0.34 seconds total** including process startup and public checks, but excluding independent grading. It made no model calls. It did not increase accuracy over the corrected drafts. It avoided generation on a problem with an exact representation. The SQL tasks do not supply an equivalent complete public specification in executable form.

## Audit the counts

Run `python3 -B harness/replay.py` from the repository root. [Client outcomes](clients.json) retain grades, public checks, call and token counts, cutoffs and solver outcomes. The replay compares saved grades; it does not regenerate answers, rerun the private grader or execute SQL. See [review and grounding](review.md) for the separate component tests and [calibration](calibration.md) for the proposed learning experiment.
