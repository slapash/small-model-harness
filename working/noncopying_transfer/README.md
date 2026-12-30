# Track A1 — Non-Copying Transfer & Latency vs. Plain Text (`[BOS, span]` on Frozen `LFM3-1.7B`)

Does the zero-parameter frozen **Block-0 `[BOS, span]`** donor transfer *out of synthetic copy tables* onto non-copying tasks where `LFM3-1.7B` (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`, BF16 SDPA, zero LoRA) must compute/reason over an injected multi-token coprocessor result—and how does it compare head-to-head against plain-text prompting on accuracy, cached-tail reuse, and GPU wall-clock latency?

## 1. Held-Out Non-Copying Accuracy (32 Counterfactual Pairs = 64 Rows Each)

Every task uses strictly disjoint dev (8 pairs) vs. test (32 pairs) items, 0 BPE boundary merges, unrestricted full-vocab next-token argmax (`' Yes'` / `' No'`), and dev-only prompt selection (`dev_visible >= 7/8` gate before touching test):

| Task (Span Width) | Verdict | `visible` (Plain Text) | `native_b0` (Oracle) | **`bos_b0` (`[BOS,span]` B0)** | `bos_b2` (B2) | `bos_b0_single` (Per-Token) | `blank` | `wrong_bos_b0` (Orig / Rev) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`tool_compare`** (3-tok 4-digit balance ≥ cost) | **PASS** | 32/32 (`64/64`) | 32/32 | **32/32** (`64/64`) | **32/32** | **0/32** | 0/32 | 0/32 / **32/32** |
| **`nl_semantic`** (2-tok unseen concrete noun phrases → world knowledge) | **PASS** | 29/32 (`61/64`) | 29/32 | **26/32** (`58/64`) | 25/32 | 25/32 | 0/32 | 0/32 / **26/32** |
| **`code_lint_2tok`** (2-tok identifier scope) | **`dev_visible_gate`** | `0/8` dev | `0/8` dev | stopped before test | — | — | — | — |

**Key mechanistic finding (`bos_b0` vs. `bos_b0_single`):** On 3-token 4-digit numbers (`[' ', '125', '0']`), encoding the span jointly (`[BOS, span]` → `32/32`) vs. encoding each token independently (`[BOS, tok]` → `0/32`) is night-and-day: Block-0 short-conv span context is strictly required to bind multi-token numbers for arithmetic comparison.

## 2. Cached Hybrid KV+Conv Tail & Honest GPU Wall-Clock Latency (Tesla T4)

Shared 239-token system+tool-policy prefix prefilled once into LFM3's hybrid KV+conv cache, followed by a 37-token (`nl_semantic`) or 54-token (`tool_compare`) tail (`max_plain_cache_vs_uncached_diff = 0.0`):

| Metric (25 timed GPU trials, `torch.cuda.synchronize()`) | Plain Text | Block-0 `[BOS, span]` | Delta |
|---|---:|---:|---:|
| **Uncached full forward (276 tok)** | **369.9 ms** (p90 371.7) | 373.8 ms (p90 375.0) | `+3.9 ms` (`+1.1%`) |
| **Cached tail (37 tok, excl. 5.4 ms cache deepcopy)** | **87.4 ms** (p90 88.2) | 92.9 ms (p90 94.5) | `+5.4 ms` (`+6.2%`) |
| **Cached-tail accuracy (`tool_compare` / `nl_semantic`)** | `32/32` / `21/32` | `32/32` / `22/32` | matches plain text |

## Takeaway & Scope
- **What works:** Zero-parameter Block-0 `[BOS, span]` genuinely transfers beyond copy tables to non-copying arithmetic comparison (`32/32`), world-knowledge semantic reasoning over 64 unseen 2-token noun phrases (`26/32`), and cached hybrid KV+conv tails.
- **Honest limit:** At a `1:1` token-to-slot ratio, latent writes **do not beat plain-text prompting** on speed (`+3.9–5.4 ms` extra donor/hook overhead) or accuracy (`<= visible`). To beat plain text, a latent channel must exploit something plain text cannot do in 1 token—tested next in [`working/soft_superposition`](../soft_superposition/README.md).

Replay offline: `python3 -B working/noncopying_transfer/replay.py`. Full receipts in [`result.json`](result.json); source in [`probe.py`](probe.py).
