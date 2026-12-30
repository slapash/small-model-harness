# Overnight 14-Cycle Preregistered Study (`overnight/`)

This directory contains the self-contained preregistered experiment harness, offline replay scripts, independent audit scripts, and cycle audit JSON summaries for the **14-cycle frozen `LFM3-1.7B` latent-binding study** (42 GPU runs: 23 passes filed in [`../working/`](../working/README.md) and 19 failures/gated runs filed in [`../fails/`](../fails/README.md)).

See [`../OVERNIGHT_LOG.md`](../OVERNIGHT_LOG.md) for the complete preregistered hypotheses, dev locks, commit hashes, and adversarial critic audits for every cycle.

## Summary of the 14 Cycles (All Frozen `LFM3-1.7B`, BF16 SDPA, Zero LoRA)

| Cycle | Focus | Pass / Fail | Key Finding | Audit JSON |
|---|---|---|---|---|
| **C1** | Multi-slot hidden values (`pair`, `quartet`, `edit`) | 3 / 0 | Universal B2 writer passes 2- and 4-key hidden values (`64/64`, `63/64`, `64/64` sets). | [`cycle1.json`](cycle1.json) |
| **C2** | Hybrid KV + short-conv cache branching (`fork`, `chunk`, `replay`) | 3 / 0 | Prefill once and branch/replay tails matches uncached decisions on `1,535/1,536` rows (`max Δ ~ 0.38–0.41` BF16 drift). | [`cycle2.json`](cycle2.json) |
| **C3–C5** | Open-vocab lexical values across ID bands & scalar gain fixes | 0 / 9 | High IDs `[60k,128k)` fail even visible text (`8/16` dev); on valid `[0,60k)` words, 590K learned writer drops to `88/128` sets (C4) and scalar gain fails to rescue (`99/192`, C5), whereas 4-token phrase donors hit `126/128` & `187/192`. | [`cycle3.json`](cycle3.json), [`cycle4.json`](cycle4.json), [`cycle5.json`](cycle5.json) |
| **C6–C7** | Zero-parameter frozen early-exit `[BOS, v]` (blocks 0–2) at 2 & 4 keys | 5 / 1 | **Zero learned parameters:** 2-token `[BOS, v]` early-exit crushes the 590K learned writer on open-vocab 4-key tables (`178/192` vs `79/192` sets; `1,511/1,536` rows). Solo `[v]` without BOS fails (`47/64`). | [`cycle6.json`](cycle6.json), [`cycle7.json`](cycle7.json) |
| **C8–C10** | Free greedy multi-token spans (2–4 tokens) & Block 0 vs Block 2 depth | 3 / 6 | Block-2 transplants lose multi-token continuation even for the native oracle (`41/96` sets) due to blocks 0–1 short-conv mixing. Moving to **Block 0** fixes it: context-free `[BOS] + span` passes 3-token (`29/32`) and 4-token (`31/32`) free greedy spans (vs `12/32`, `4/32` at B2). | [`cycle8.json`](cycle8.json), [`cycle9.json`](cycle9.json), [`cycle10.json`](cycle10.json) |
| **C11–C12** | 2–4 hop continuous soft/hard relays & hard-query isolation | 3 / 3 | Full-vocab continuous soft bridges pass 2-, 3-, and 4-hop relays (`180/180`, `178/180`, `179/180` exact paths) with causal first-step swaps. On C11's 3 hard failure rows, learned B2 writer collapses (`23/96`), while zero-param `[BOS, query]` hits `96/96` (`768/768`). | [`cycle11.json`](cycle11.json), [`cycle12.json`](cycle12.json) |
| **C13** | Jointly hidden query + 5–7 hidden values (`dual_five/six/seven`) | 3 / 0 | Independent `[BOS, token]` B2 donors for both query and all 5–7 values score `96/96` sets (`768/768` rows, 0 ties) with exact Q/V swap reversals. | [`cycle13.json`](cycle13.json) |
| **C14** | Fully hidden shuffled 8–10 row tables (`cube_eight/nine/ten`) | 3 / 0 | All 17–21 varying tokens (shuffled keys, values, query) masked as ` item` with disjoint dev/test alphabets: both B2 `joint` and **B0 `early`** `[BOS, token]` score **`96/96` cubes (`768/768`, 0 ties)** with 3-axis Q/K/V swap reversals (`96/96` each), beating learned writer (`54/96`) and mixed-manifold `exposed` (`76/96`). | [`cycle14.json`](cycle14.json) |

## Offline Verification

All unit tests, replay verifiers, and `--check` audits run automatically inside `python3 -B scripts/verify --full` (Python 3.11+ stdlib only, no GPU or model download required).
