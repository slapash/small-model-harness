# R1 · Does an internal integer sum change a real Hermes release audit?

Base tree: 7e9309e1cba43ae29b89982ec0f03852d47fc049. Fixed LiquidAI/LFM3-1.7B
f72dfe953f534820b0cbbbff63b003fd2d43ced5, BF16 SDPA, greedy, thinking disabled,
fresh cache per request. No trained parameters. Explicit one-cartridge selection.

1. Preflight: verify snapshot, BOS, parameters, zero-delta/logit parity, live
   nonzero intervention and hook removal. Unit test strict decimal and tool
   boundaries. Only development fixtures (distinct names and sizes) for prompt
   selection. Require exact visible answers on both sides of the dev quota.
2. Freeze before model evaluation of the actual `internals/weights/*.safetensors`
   ledger. Its metadata and ground truth are known to the operator, not a blind
   population sample. Report every attempt. Actual Hermes AIAgent, minimal
   isolated system, one read-only list_artifacts tool, no shell or calculator.
   No scripted calls: LFM must request the listing and finish unaided. Both arms
   see identical requests. Score the complete trimmed output: exact decimal
   bytes, space, SHIP if within quota (inclusive), SPLIT otherwise. Quota is a
   hypothetical release constraint; do not publish, move or modify anything.
3. Primary: all artifacts, 50000000 bytes. Require a wrong numeric stock answer
   (not timeout, malformed tool call, budget exhaustion or formatting alone),
   correct augmented answer, visible and native correct, blank not correct and
   wrong donor follows the alternative ledger. Counterchecks: drop largest at
   same limit, then keep all files and change limit to 70000000. Require the
   augmented action to flip. Compare to independent file metadata + integer
   policy; no superiority claim over that baseline or text on a tie.

The tool emits only names and sizes. The runtime locates decimal spans, reads
operand codes from input embeddings and sums integers. Only a numeric fact,
never the action, is written after block 0. Compare unmodified stock, literal
text, identity on blank slots, full-context native donor, local donor (primary)
and same-width swapped donor, with the same recipient IDs on hidden arms.
Dev and test do not share names, operands, totals or quotas. Stop on broken
visible gates; do not retune on test. No rollout to the live Hermes profile.
