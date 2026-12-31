# Field v1: the router lost valid calls

**The run finished. The router failed the preregistered test.** Compared with stock LFM3, it broke 187 correct answers and fixed 21. It also lost to the deterministic rules, breaking 18 answers and fixing one. Keep `lfm3-agent` opt-in.

## BFCL v4 component panel

Correct answers on the same questions, scored locally. These are not official leaderboard scores.

| Question type | Questions | Stock LFM3 | Rules only | Router + LFM3 |
|---|---:|---:|---:|---:|
| Simple Python | 100 | 91 | 3 | 3 |
| Multiple tools, one required | 100 | 88 | 2 | 2 |
| Irrelevant tools | 100 | 73 | 98 | 81 |
| **Total** | **300** | **252 (84.0%)** | **103 (34.3%)** | **86 (28.7%)** |

To pass, the router had to beat both controls overall and match or beat stock on each required-call category. Always declining to call would score 100/300. The router abstained correctly more often than stock, but that obscures the loss on required calls: **5/200 vs 179/200**.

On those 200 questions the router picked the right tool 171 times, the wrong tool four times and none 25 times. It emitted only six calls, five correct. The [stage records](stages.json) locate the drop between selection and emission; they do not isolate the causal effects of extraction, validation or the prompt.

The [protocol](../../OVERNIGHT_LOG.md) and [runner](../../lfm_runtime/agency/field_job.py) were frozen at `9e06cc0`; the [scorer](../../lfm_runtime/agency/field_score.py) is at `2f212dd`. The panel used a salted digest order, excluding duplicate goals and prior pilot/development questions. All arms saw the same task and available tools. The [local grader](../../lfm_runtime/agency/field.py) requires the right tool and accepted arguments, or a valid no-call when appropriate. Malformed or capped output earns no credit. Tool questions had a 256-token aggregate output budget, no retries and no tool execution. The model was frozen `LiquidAI/LFM3-1.7B` (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`), greedy non-thinking BF16 SDPA, zero trainable parameters. Rules used no inference. Retire the evaluated examples from model selection.

## Transfer checks and misleading positives

| Local projection | Stock | Rules | Router |
|---|---:|---:|---:|
| ToolSandbox single calls | 6/7 | 0/7 | 0/7 |
| τ² retail decisions | 0/14 | 6/14 | 6/14 |
| τ² retail final effects | 0/5 | 0/5 | 0/5 |

The six retail successes for each non-stock arm were all no-ops. Neither arm cancelled anything. Stock proposed one cancellation with incorrect arguments. The all-zero final scores do not mean the projection was unreachable: replaying the reference actions in the [bounded simulator](../../lfm_runtime/agency/field_transfer.py) reached 5/5, versus 0/5 with no actions. That check used the original local inputs, not the public rows. These are neither full simulator runs nor measures of unattended task completion.

A **separate** chat comparison tested a visible reminder, not routing. Stock and reminder each passed 9/12 IFEval instructions (three caps each). On three MultiChallenge retention conversations, stock passed none and the reminder passed one (one reminder cap). These six responses were graded blind; this small slice does not establish an improvement.

## Chart and CPU examples

![Locally scored BFCL subset: stock 252, rules 103, router 86 out of 300](comparison.png)

The [24-second demo](demo.mp4) opens with two [saved CPU examples](cpu_demo.json) from the project's development checks, then shows the held-out results. The CPU file contains six distinct requests and a repeat of the first with only one tool available. It records parsed proposals, not executed actions. These examples do not count toward the field scores.

## Recheck the saved scores

From the repository root, with [verification dependencies](../../requirements-verify.txt) installed:

```sh
python3 -B -m unittest -v lfm_runtime.agency.test_field_archive
python3 -B scripts/verify --full
```

The [archive tests](../../lfm_runtime/agency/test_field_archive.py) recompute the [totals and paired changes](result.json) from [anonymous scores and telemetry](rows.json), check the decision and cross-check stage and [batch records](batches.json). The full command also checks file hashes. This is saved-score replay, not fresh inference or independent grading. Original prompts, model text, private traces, answer keys and third-party corpora are not included. The original local audit (`python3 -B -m lfm_runtime.agency.field_score audit`) additionally checked the private inputs, IDs, predictions and blind marks.

The runner completed **351 jobs and 993 arm results** on one Colab T4: 321 tool questions with three arms per job, plus 15 chat examples with two separate jobs each. The five retail final states are derived, not additional jobs. After two time-limited batches (116 and 159 jobs), the last 76 completed the run. Only the last batch used two workers: identical warm outputs and a concurrent pair faster than twice the solo time. Recorded latencies mix both worker settings and are not standalone serving benchmarks.
