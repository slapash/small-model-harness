# Failure: KV-Bank Cached Parity & B4 Rank-16 Residual Fact Encoder

Two distinct internal-memory failures kept together so nobody builds on broken cache assumptions or distribution-matching-only encoders:

## 1. B2/E3R KV bank cached-generation parity failure (`b2_writer_preflight_gpu.json`)
- Live preflight on `LFM3-1.7B` returned `model_fail` (`4` live checks failed despite offline checks passing).
- Later fixed-length retesting ([`working/arc_lora/transport_prefill.json`](../../working/arc_lora/transport_prefill.json)) cleared **uncached fixed-length prefill** (`0.0` future-token leakage), **but cached vs. uncached continuation still disagreed** (`max abs logit diff = 0.656` bank on, `0.625` bank off).
- A persistent-KV rerun also scored `0/3` pairs vs `2/3` compact text and was stopped early.
- **Rule:** Do not use the gated KV bank during cached multi-token generation until cache parity is fixed and verified to `0.0` / tolerance.

## 2. B4 Rank-16 Residual Fact Encoder (`rank16_fact_encoder.safetensors`)
- Training a rank-16 residual encoder at block 10 via suffix KL distillation reduced distillation loss (`0.5104 → 0.0583`), **without improving downstream paired decisions**:
  - Compact text update: **`6/8` pairs** (`5/6` where the decision had to change)
  - Learned rank-16 internal update: **`2/8` pairs** — tied with zero (`2/8`), random noise (`2/8`), and no update (`2/8`).
- Lower KL distillation loss on a frozen backbone is not a proxy for downstream counterfactual accuracy. See [`history/receipts.md`](../../history/receipts.md).

## Replay offline

```sh
python3 -B fails/kv_cache_and_b4_encoder/replay.py
```
