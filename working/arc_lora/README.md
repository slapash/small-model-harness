# ARC Ordinary LoRA Baseline & Fixed-Length Prefill Causality

Two confirmed baseline findings kept here as controls for other experiments:

## 1. Ordinary LoRA on ARC (single-seed baseline)

On `LFM3-1.7B` (seed 17, 3,358 training items, 1.23M trainable LoRA parameters, epoch 1):
- **ARC-Challenge (1,165 items):** `41.55% → 67.21%`
- **ARC-Easy (2,365 items):** `52.14% → 84.02%`

This is a standard task-specific adapter baseline, not general reasoning. The looped DORY-2 comparison that failed to beat it is archived in [`fails/dory2_loop_lora`](../../fails/dory2_loop_lora/README.md).

## 2. Fixed-length prefill causality for the gated KV bank

An earlier live preflight ([`fails/kv_cache_and_b4_encoder`](../../fails/kv_cache_and_b4_encoder/README.md)) flagged apparent future-token leakage through the E3R KV bank. Separating **future content** from **sequence length** across five prefix lengths (`132, 255, 256, 257, 513`) showed:

| Check | Bank ON (max abs logit diff) | Bank OFF (max abs logit diff) |
|---|---:|---:|
| Alternate equal-length future tokens | **0.0** | **0.0** |
| Appending tokens (changed sequence length) | 2.262 | 1.570 |
| Cached vs. full continuation | **0.656** (unresolved) | **0.625** (unresolved) |

**Conclusion:** Uncached fixed-length prefill with the gated KV bank is causally clean (`0.0` leakage). However, **cached vs. uncached generation parity remains unresolved**—see [`fails/kv_cache_and_b4_encoder`](../../fails/kv_cache_and_b4_encoder/README.md).

## Replay offline

```sh
python3 -B working/arc_lora/replay.py
```
