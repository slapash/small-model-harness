# Track B — Internal Read/Routing Probes vs. Free Surface Logits (`LFM3-1.7B`)

Filed in `fails/` under our honest-reporting policy: **Task B1 (error detection) was a clear negative** against free output logits, and **Task B2 (unseen-domain tool routing) showed a strong 50%-depth early-exit win (`L12 = 100%` vs. `31.25%` zero-shot) but has a concrete structural confound** that prevents claiming deep missing-information reasoning yet.

## Task B1 — Answer-Error / Coprocessor-Need Detection (Negative Result)

240 mixed-difficulty Yes/No questions (`arithmetic`, `code_trace`, `factual`; 120 train / 40 val / 80 held-out test; test error rate `43.8%` = `35/80`). All `C`/PCA/thresholds tuned strictly on `val`; frozen on `test`:

| Detector | Val AUROC | **Held-Out Test AUROC** | System Acc @ 50% Route Budget (Gain vs. Random) |
|---|---:|---:|---:|
| **`surface_lr_all6`** *(free output logits)* | 0.7253 | **0.6927** | **87.5%** (`+7.19 pp`) |
| `neg_yn_margin` *(free `-\|Yes-No\|`)* | 0.7170 | **0.6775** | **87.5%** (`+7.73 pp`) |
| `full_entropy` *(free output entropy)* | 0.7308 | 0.6533 | 85.0% (`+6.33 pp`) |
| `probe_L6` *(selected as `best_val_layer`!)* | 0.8187 | **0.5759** | 77.5% (`+1.56 pp`) |
| `probe_L12` *(50%-depth early exit)* | 0.8159 | 0.6819 | 77.5% (`+4.30 pp`) |
| `probe_L14` (`pca32`) | 0.7967 | 0.7143 | — |
| `probe_L22` *(post-hoc best test layer)* | 0.7665 | 0.7473 | — |
| `combined_bestL_pca16_plus_surface` | — | **0.6298** | 92.5% @ 70% rate (`+5.63 pp`) |
| `shuffled_label_null` *(control)* | 0.4533 | 0.4794 | — |

**Harsh Critic Audit (B1):**
1. **Free surface logits won:** The val-selected internal probe (`L6`: `0.5759`) and the combined probe (`0.6298`) both *underperformed* free final-layer logit features (`0.6927`).
2. **Cross-domain error-rate confound:** Base accuracy differed sharply across domains (`factual` 70–100% vs. `arithmetic` 45–50% and `code_trace` 46–52%). Early layers (`L6`/`L12`) could achieve high val AUROC (`0.82`) partly by separating factual questions from math/code questions rather than detecting within-domain errors.

## Task B2 — Unseen-Domain Tool-Need Router (Promising Signal, Confounded)

120 length-matched pairs (`answerable` vs. `needs_tool`; 60 train pairs on 4 domains, 20 val pairs on 2 domains, **40 held-out test pairs on 4 completely unseen domains**):

| Router | Test AUROC | Test Acc (Frozen Val Thresh) |
|---|---:|---:|
| `zero_shot_prompt_router` *(24-layer plain-text prompt)* | 0.3959 | **31.25%** |
| `prompt_length_only` *(shortcut check)* | 0.6906 | — |
| `surface_lr_all6` *(free final-layer logits)* | **1.0000** | 73.75% *(threshold shifted across domains)* |
| `full_entropy` *(free final-layer entropy)* | **1.0000** | — |
| **`probe_L12` / `probe_L14` (50%-depth early exit)** | **1.0000** | **100.0% (`80/80`)** |

**Harsh Critic Audit (B2):**
- `probe_L12` (stopping halfway through the model at 50% FLOPs) crushed zero-shot prompting (`100%` vs. `31.25%`) and maintained a stable threshold across all 4 unseen domains where `surface_lr_all6` drifted to `73.75%`.
- **Confound to fix before promoting to `working/`:** In B2, `answerable` prompts contained **two numbers** (value + threshold) while `needs_tool` prompts contained **one number** (threshold + non-numeric status). Both `L12` and free `full_entropy` (`1.0000` AUROC) can exploit a 1-vs-2 number cue. A clean follow-up must put an **irrelevant distractor number** (e.g., `"Room ID: 304"` or `"Zone code: 215"`) in every `needs_tool` prompt so both classes contain exactly 2 numbers!

Replay offline: `python3 -B fails/read_probes_vs_surface/replay.py`. Full receipts in [`result.json`](result.json); source in [`probe.py`](probe.py).
