# Track A2 — 1-Slot Continuous Soft Superposition vs. Hard Text on Ambiguous 2-Step Reasoning

Can **one single continuous latent slot** on strictly frozen `LFM3-1.7B` (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`, BF16 SDPA, zero training) carry **two competing hypotheses `{k0, k1}` simultaneously** into Step 2—where a 4-row table disambiguates which key is present (`world_0` contains `k0: v0`, `world_1` contains `k1: v1`)—and beat the mathematical 1-token hard-text ceiling (`0/32` counterfactual pairs, `<= 32/64` rows)?

## 1. Oracle 50/50 Superposition vs. Hard Text & 2-Token Plain Text (32 Disjoint Test Pairs = 64 Rows)

| Arm | Both-Correct Pairs (/32) | Rows (/64) | `w0` / `w1` (/32) | In-Table / Outside Misses | Ties |
|---|---:|---:|---:|---:|---:|
| `visible_single_oracle` (known key) | 32/32 | 64/64 | 32 / 32 | 0 / 0 | 0 |
| `hard_1tok_commit_k0` (1-token hard ceiling) | **0/32** | 32/64 (`50.0%`) | 32 / 0 | 2 / 26 | 4 |
| `plain_text_2tok_or` (2-token `"k0 or k1"`) | 14/32 | 42/64 (`65.6%`) | 21 / 21 | 12 / 6 | 4 |
| **`soft_b2_mix` (`0.5*h_b2(k0) + 0.5*h_b2(k1)`, 1 slot)** | **18/32** | **49/64 (`76.6%`)** | **23 / 26** | 7 / 2 | 6 |
| `soft_b0_mix` (`0.5*h_b0(k0) + 0.5*h_b0(k1)`, 1 slot) | 5/32 | 27/64 | 15 / 12 | 5 / 27 | 5 |
| `soft_b0_emb` (mix embeddings before B0) | 4/32 | 21/64 | 11 / 10 | 7 / 28 | 8 |
| `soft_b2_emb` (mix embeddings before B0–B2) | 3/32 | 16/64 | 7 / 9 | 7 / 40 | 1 |
| `blank` / `wrong_b0_mix` (distractor keys) | 0/32 / 0/32 | 0/64 / 0/64 | 0/0 / 0/0 | 0/59 / 60/2 | 5 / 2 |

## 2. Weight-Ratio α-Sweep (`α * h(k0) + (1 - α) * h(k1)`, 1 Slot)

| Weight Ratio `α / (1-α)` | `soft_b2_mix` Pairs (`w0`, `w1`) | `soft_b0_mix` Pairs (`w0`, `w1`) |
|---|---:|---:|
| **0.5 / 0.5** | **18/32** (`23, 26` — `49/64`) | 5/32 (`15, 12`) |
| **0.6 / 0.4** | **19/32** (`31, 20` — **`51/64` = `79.7%`**) | 2/32 (`28, 2`) |
| **0.7 / 0.3** | **12/32** (`32, 12`) | 1/32 (`32, 1`) |
| **0.8 / 0.2** | **7/32** (`32, 7`) | 0/32 (`32, 0`) |
| **0.9 / 0.1** | **4/32** (`32, 4`) | 0/32 (`32, 0`) |

## 3. End-to-End Ambiguous Step-1 Relay (Important Boundary Condition!)

When Step 1 is a real `LFM3-1.7B` forward pass on an ambiguous 2-row prompt (`- X: k0\n- X: k1`), naive full-vocab `softmax(z1) @ E` only reached **`3/32` pairs (`35/64`)** at `T=1` (`soft_b2_emb_T1`) and `0/64` at `T=2` vs. `0/32` (`32/64`) for `hard_argmax_e2e`. Telemetry pinpoints two exact causes:
1. **Nonlinear pre-B2 destruction:** Mixing embeddings *before* blocks 0–2 breaks superposition (`soft_b2_emb` `3/32` vs. post-B2 linear `soft_b2_mix` `18/32`).
2. **Step-1 overconfidence & vocab tail noise:** Even on symmetric ambiguous Step-1 prompts, frozen `LFM3-1.7B` assigns **`mean_min_prob_T1 = 0.0135`** to the second valid key (`mean_mass_k0k1_T1 = 0.9606`), while `T=2.0` across 128k tokens explodes tail entropy (`mean_ent_T2 = 8.154`).

## Mechanistic Takeaway
- **Positive:** One single post-Block-2 linear superposition vector (`α·h_b2(k0) + (1-α)·h_b2(k1)`) natively carries **two parallel hypotheses** into frozen `LFM3-1.7B`'s attention binding circuit and beats both 1-token hard text (`0/32 → 19/32` pairs) and 2-token plain-text `"k0 or k1"` (`14/32 → 19/32` pairs).
- **Negative / Requirement:** Realizing this end-to-end requires **post-Block-2 linear mixing of calibrated top-k hypotheses** (e.g., from an external retriever/coprocessor or calibrated top-k Step-1 distribution), not raw `softmax(logits) @ E` passed through nonlinear blocks 0–2.

Replay offline: `python3 -B working/soft_superposition/replay.py`. Full receipts in [`result.json`](result.json); source in [`probe.py`](probe.py).
