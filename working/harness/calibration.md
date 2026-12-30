# Can the harness learn when to intervene?

**Proposed experiment.** Neither GLiNER nor d1 has been recalibrated on the [published diagnostics](review.md). The idea is to learn a decision policy outside the frozen models. A useful policy must improve the outcome of the task, not merely assign better probabilities to mistakes.

## Two predictions, two kinds of evidence

| Question | Inputs available before acting | Outcome to verify later |
|---|---|---|
| Did the tool call bind the right roles? | GLiNER span scores, offsets, competing spans, agreement with explicit roles | Independent role labels or a confirmed correction, not just a successful API response |
| Is this draft wrong? | d1 scores in both option orders, disagreement, public checks, task family | Independent task grader or verified user feedback, not the critic’s own vote |

A successful booking in the wrong direction would be a successful API call and a failed task. Conversely a correct draft flagged for review may survive unchanged. **An alarm is neither a failure nor a fix.**

Record successes as well as mistakes, including cases where the policy stayed silent. Audit a sample of those silent cases to measure missed errors. Treat missing outcomes as unknown. Keep only the necessary features, decision, model and policy versions, cost and verified outcome. Do not needlessly retain user text or private model traces.

## Test the intervention, not just the score

1. **Collect new cases.** Keep these published examples out of fitting and model selection. Split by time and problem family; keep paraphrases, translations and alternate candidates from the same problem together. Reserve a final, unseen period.
2. **Fit on earlier data.** Start with a simple logistic calibration of each signal separately. Choose two cutoffs on a distinct validation set, leaving an abstention region. Compare with raw scores and a fixed rule. Report Brier score, coverage, false alarms and misses by language and task. A score transformation alone cannot repair a bad ranking.
3. **Compare actions on identical drafts.** In a sandbox, score keeping the draft, a generic retry, and a targeted repair. Compare with a fixed policy at matched compute, and shuffle the learned scores as a negative control. Never replay a real external action for a counterfactual. Missing alternative outcomes do not count as wins.
4. **Freeze before testing.** Count wrong → right and right → wrong transitions on the final split. Report net repairs per assigned task, uncertainty grouped by problem, extra tokens and latency. Predefine the maximum regressions, cost ceiling and minimum sample size before collection. Reject a policy that breaches either budget or fails to beat the strongest fixed policy; if uncertainty still includes no gain, keep it in observation mode.

A calibrated model may suggest a clarification or another check. It must never grant permission, override a hard constraint or silently change the target of an action. Version the policy separately so it can be rolled back without changing the generator.
