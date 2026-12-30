# When should a second model intervene?

The SQL reviewer and the argument checker answer different questions. A reviewer has to notice that a plausible solution violates a requirement. An argument checker can point to two specific spans in the request and ask whether the proposed call reverses their roles. Neither experiment measures how often another generation repairs the mistake.

## SQL: would you send this draft back?

We paired a correct and an incorrect SQLite query for each of three requirements. Both passed the visible example. An **alarm** means “reconsider,” not “the replacement is correct.”

| Policy | Bad queries flagged / 3 | Good queries flagged / 3 |
|---|---:|---:|
| Visible example only | 0 | 0 |
| Always flag | 3 | 3 |
| LFM2.5-1.2B, free-text critique | 3 | 3 |
| LFM2.5-1.2B, one A/B token | 0 | 0 |
| d1-2B, native choice | 2 | 0 |

The first critic behaved like “always flag” here. Constraining its output gave the opposite failure. The free-text arm used Pi's system prompt too, so this compares **policies**, not just model weights. LFM2.5 used Q4_K_M. d1 used Q8_0 and the native `/v1/systemone` choice interface, not generated prose. At about 1.73B parameters d1 is a specialist, not a smaller replacement for the main model.

For both choice policies, swap option order and require agreement; otherwise abstain. Models saw the requirement and query, not a case ID, reference answer or private test. With either the requirement or query hidden, d1 caught no errors. With the requirement reversed it caught two of three errors with one abstention and no false alarm. Four of the six fixed queries received the right decision under **both** requirements.

### Does that transfer?

We froze the decision rule and tried 12 new contrasts. Each crosses two requirements with two queries: the same query is correct for one requirement and wrong for the other. Neither the wording of the requirement nor the query alone predicts the label. These are 48 decisions, **not 48 independent problems**.

| d1 on new contrasts | Result |
|---|---:|
| Bad flagged | 16/24 |
| Good flagged | 2/24 |
| Abstentions | 1/48 |
| All four decisions correct | 4/12 |
| Mean time per candidate, both orders | 3.346 s |

**Reject automatic retry.** The screen required at least 16 detections and no false alarms. `union` and `division` each produced a false alarm and a missed error. Only `case`, `extreme`, `join` and `mean` survived all four decisions. A higher threshold might trade coverage for fewer false alarms, but it cannot be selected and evaluated on these rows.

[Inspect the tasks, SQL and votes](review.json) · [How to test calibration](calibration.md)

## Arguments: which city goes in which field?

> I need to reach Bern by noon. I start in Zurich.

Both city names occur in the request. A presence check therefore accepts `from=Bern, to=Zurich`. The rules abstained on this phrasing; the local extractor identified Zurich as the origin and Bern as the destination. This makes the reversal detectable without asking another model to solve the entire task.

**First test, negative result.** On 12 active routes, literal matching accepted every swap. Simple rules and standalone GLiNER each detected 8/12. The extractor did not beat the rules. Trying the extractor only after a rule abstention reached 10/12 *after inspecting the results*. That suggested a new test; it was not confirmation.

**Fresh test.** Freeze a rule-first policy. Use explicit roles first. For missing roles, ask GLiNER for one unambiguous span per role with exact source offsets. Never override an explicit match; abstain on duplicate or conflicting evidence. Compare both policies on the same 20 active English/French requests, with three proposed calls per request, plus four controls.

| Outcome | Rules | Rules + fallback |
|---|---:|---:|
| Correct pair supported | 8/20 | 16/20 |
| Swap caught | 8/20 | 16/20 |
| Invented argument caught | 8/20 | 16/20 |
| Incorrect pair supported | 0/40 | 0/40 |
| Incomplete request: abstained | 2/2 | 2/2 |
| Inactive request: pair supported | 2/2 | 2/2 |

The hybrid abstained on the other four active requests. It supported 9/10 English and 7/10 French routes. The local fallback ran for 12 of 24 texts (median 256 ms on two CPU threads, excluding model load). A service connection failed before any predictions; all results here are local, using `fastino/gliner2.5-multi-v1` revision `7b005274e82da37dcf1f5fd9d6a2ef413c6a004c` at threshold 0.5.

**Use as an advisory check, not permission to act.** Translation and cancellation examples still supplied valid roles. A system that treats support as authorization would act on both. No live bookings or external actions were part of this test.

[Per-proposal decisions](routes.json) · [Replay counts](replay.py) · [Back to the client study](README.md)
