# LFM3 in Hermes: what should choose the next action?

**Decision: keep deterministic checks for these two operations. Reject the adapter.** The guarded frozen model solved eight held-out decisions and the trained readout solved seven, but they solved different ones. Applying the evidence rules without either model solved all 18. The check already has enough information to produce the entire action. Asking the model to agree with it loses coverage.

This tests one step derived from a real tool result, **not** how many complete Hermes jobs run unattended. The transfer design was frozen at `895d21d`. No deployment, cloud compute or base-weight edits.

## A · What we replayed

From 5,690 candidate records across 147 project keys, the local miner selected 72 verifiable decisions. It paired Hermes calls with receipts and read Antigravity tool events. No archived command was re-executed. The private fixtures retain structural counts, anonymized line identities and hashed provenance, not commands, project paths, transcript prose or file bodies. They stay outside Git in `~/.cache/lfm3-replay/dec31/`. The split checks time order and separation by project key, source family, session, visible input and receipt. All 72 passed reference execution.

| Split | Decisions | Sessions | Projects | Hermes / Antigravity | Source families |
|---|---:|---:|---:|---:|---|
| Earlier training | 36 | 28 | 21 | 36 / 0 | Python, pytest |
| Development | 18 | 17 | 16 | 14 / 4 | Docs, shell, unittest |
| Later held-out | 18 | 18 | 14 | 12 / 6 | Web, data, Node |

* **Read or finish:** Given a requested interval and a simulated first page of up to 16 lines, fetch the missing inclusive range once or stop. The verifier compares the reconstructed buffer with the archived interval, not with an assistant's claim.
* **Report or defer:** Use actual test totals and exit status. Report the failure count if there are failures, report the passing count only on clean success, otherwise defer. Correctly reporting a failure is not a repair.

The action protocol is constructed, not the original conversations. Test verbs were renamed, not given new meanings. Source, time, project and labels shifted together; these results cannot isolate the reason transfer failed. A correction cue is not a verified intervention. Misses count unsolved decisions, not human takeovers. We did not measure complete job success, long loops, or the rate of frontier fallback.

## B · One inference path

The existing local Hermes-compatible engine and server now expose opt-in decision modes. They use an explicit single-message evidence contract, not arbitrary Hermes conversations. The runtime sees the instruction and evidence only, not the private verifier, desired action or split. We ported boundary checks rather than importing an evaluator that can consult expected answers. The internal write remains testable alongside literal text. This is not a wholesale SafeOps merge or a new cache, feedback-loop or general grammar benchmark.

Frozen LFM3-1.7B `f72dfe953f534820b0cbbbff63b003fd2d43ced5`, CPU BF16 SDPA, greedy, thinking disabled. Free generation was capped at 24 tokens; this is a short-action budget, not unlimited model capability. Timings below are warm engine medians per held decision, not end-to-end Hermes latency. Peak process RSS observed: 3,942,528 KiB.

| Method | Dev / 18 | Held / 18 | Held median | Held misses |
|---|---:|---:|---:|---|
| Stock | 1 | 0 | 3.194 s | 18 invalid |
| Allowed first token | 4 | 0 | 1.525 s | 10 invalid, 4 wrong actions, 4 wrong arguments |
| Same + visible computed fact | 5 | 0 | 1.580 s | 16 invalid, 2 wrong arguments |
| Guarded frozen choice | 9 | 8 | 0.493 s | 10 abstentions |
| Guarded rank-two readout | 11 | 7 | — | 11 abstentions |
| Same binder, no model | 18 | 18 | — | None |

Only cases solved by the visible fact qualified for a latent test. On those five selected development cases, internal and full-prefix native writes each solved 5, a single wrong digit solved 1, and a blank solved 3. This does not beat text and is not an all-case score. **No held case qualified**: internal, native, wrong and blank were not run on test. There is no held latent accuracy to report.

## C · What broke and what helped

On development, 14 stock outputs exhausted the budget during thinking. Constraining just the first token reduced invalid outputs to two but exposed 12 wrong action choices. The guard instead masks choices to the evidence type, takes one model proposal, binds arguments from the evidence and refuses inconsistent proposals. Its output is compiled, not free generation. The held first-token method made eight unsupported success claims; the guard released none. That is not a general safety guarantee.

| Required action on held data | Available | Frozen + guard | Adapted + guard | Rules |
|---|---:|---:|---:|---:|
| Fetch missing lines | 5 | 0 | 5 | 5 |
| Finish the read | 4 | 4 | 0 | 4 |
| Report test success | 4 | 4 | 0 | 4 |
| Report failures | 4 | 0 | 1 | 4 |
| Defer | 1 | 0 | 1 | 1 |

The frozen model lost every case that required fetching more data, reporting a failure or deferring. The adapter gained seven of those but lost **all eight** earlier successes. Do not combine them by selecting the correct arm per example: that would require knowing the answer. Use the evidence directly where the decision is fully specified.

## D · Transfer test, not a general-agent LoRA

The rules already left no unsolved development cases, so a broad trajectory fine-tune was not justified. We ran a diagnostic: a rank-two residual on the five action scores from the frozen last hidden state, 4,106 parameters, 36 verified training decisions, seed 42, 120 full-batch Adam steps at 0.01. Training choices improved from 21/36 to 36/36. Identical fit digest on both evaluations. No weight export.

Promotion required beating **both** the frozen guarded choice and the rules without new unsafe positive proposals or unsupported releases. This cannot pass when the rules are perfect. On dev the adapter proposed three unjustified successes, one newly introduced; none escaped. Held proposals added zero new unsafe positives and released none, but coverage regressed. **Rejected.** No conclusions about larger LoRAs or general reasoning follow.

For a broader benchmark, retain the original user goal and multiple plausible actions in an isolated snapshot. Test choices that rules cannot already settle, such as which source file to inspect after a failing test. Grade final state independently and record any human or frontier rescue. Use a new sealed split, not this one.

## Verification

From the worktree root: `python3 -B -m unittest discover -s lfm_runtime -t .` and `scripts/verify --full`. The public checks do not require the private archives. On a development prompt the loopback chat endpoint matched saved output for stock, constrained, visible, internal and guarded modes. This smoke check is not a usage rollout.

For the local owner only, the following Python regrades the saved records without model inference or mining. Run from the worktree root with assertions enabled. It checks split seals via `load`, arm eligibility, per-row grades, paired decisions, and matching fit metadata. No test records should be regenerated or tuned on.

```python
from lfm_runtime.personal.run import *
from lfm_runtime.personal.adapt import assess
from lfm_runtime.personal.world import reference
from collections import Counter
import json
fit=None
for name in ('dev','test'):
 rows=load(name); n=0
 for arm in ARMS:
  if arm in LATENT and name=='test': assert not results(name,arm).exists();continue
  data=list(map(json.loads,results(name,arm).read_text().splitlines())); expected=eligible(rows,list(map(json.loads,results(name,'decision-visible').read_text().splitlines()))) if arm in LATENT else rows
  for r,v in zip(expected,data,strict=True):
   assert v['id']==r['id'] and v['grade']==score(r['case'],name,v['raw'],v['trace']['eos']);n+=1
 a=json.loads((ROOT/f'{name}-adapter.json').read_text()); ps=a['paired']; d=assess(name,rows,[p['orig'] for p in ps],[p['pick'] for p in ps]); assert all(a[k]==v for k,v in d.items()) and (fit is None or fit==a['fit']); fit=a['fit']
 assert [p['base'] for p in ps]==[json.loads(l)['grade']['solved'] for l in results(name,'decision-guarded').read_text().splitlines()]
 print(name,n,d['counts'],Counter((reference(r['case']).split('(')[0],p['base'],p['adapted']) for r,p in zip(rows,ps,strict=True)))
```
