# Failure / Unproven: DORY-2 Looped LoRA on ARC Science

**What happened:** A recurrent looped-LoRA architecture showed a genuine depth-generalization gain on synthetic 5–8-hop problems (`31.25%` at 1 pass → `48.44%` at 3 passes using the same weights; counterfactual pairs `8.59% → 25.00%`). However, when transferred to real-world ARC science questions (`LFM3-1.7B`, seed 17), it **failed to establish an advantage over an ordinary non-looped LoRA** despite having slightly more trainable parameters (`1.31M` vs `1.23M`).

## ARC Comparison (seed 17, single run)

| Benchmark | Frozen | Ordinary LoRA (ep1, k=1) | Loop LoRA (ep1, k=2) | Ordinary LoRA (ep2, k=1) | Loop LoRA (ep2, k=2) |
|---|---:|---:|---:|---:|---:|
| **ARC-Challenge (1,165)** | 41.55% | 67.21% | 67.64% (+0.43 pp) | 65.15% | 65.06% (−0.09 pp) |
| **ARC-Easy (2,365)** | 52.14% | **84.02%** | 82.96% (−1.06 pp) | 82.49% | 83.72% (+1.23 pp) |

- At epoch 1, `+0.43 pp` on Challenge is ~5 answers while `-1.06 pp` on Easy is ~25 fewer answers; extra passes (`k=3, k=4`) monotonically degraded accuracy (`64.38%`, `61.20%` Challenge).
- Keep the ordinary LoRA as the baseline ([`working/arc_lora`](../../working/arc_lora/README.md)); only revisit looping for genuinely depth-sensitive multi-hop tasks with matched iso-parameter and iso-compute controls.

## Replay offline

```sh
python3 -B fails/dory2_loop_lora/replay.py
```
