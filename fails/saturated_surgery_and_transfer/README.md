# Failure / Null: Specialist Switching, Saturated `w2` Surgery, & Fieldkit Transfer

Three connected lessons from the Switchboard adapter family (`seeds 17 & 41`):

1. **Specialist switching provided zero accuracy gain on Switchboard:**
   - Shared adapter (`1,024/1,024`), matched specialist (`1,024/1,024`), and **deliberately mismatched specialist (`1,024/1,024`)** all tied on both seeds.
   - Even though effective weight updates $\Delta W = \frac{\alpha}{r}BA$ cleanly fingerprint all `4/4` specialists across seeds (with `w2` most aligned across all 24 blocks), the benchmark only required learning the communication protocol, not specialist routing.
2. **`w2` weight surgery was run on a 100%-saturated panel (`surgery.json`):**
   - On the 128-case Switchboard dev set (frozen `4/128`), **every** adapter ablation stayed at **`128/128`**: `full`, `no_w2`, `only_w2`, and norm-matched `matched_other`.
   - Removing `w2` lowered mean decision margin more than a norm-matched edit elsewhere (`16.01 → 13.07` vs `14.89` seed 17; `16.76 → 13.75` vs `15.35` seed 41), showing `w2` is consequential—but saturated accuracy cannot establish necessity or behavioral localization. Always run causal weight surgery on **non-saturated** tasks.
3. **Synthetic perfection collapsed on real tables (`Fieldkit`: `0/1,470` grounded answers):**
   - Evaluating the exact same `shared17` and `shared41` adapters on 1,470 English/French table questions yielded `1,464` and `1,387` malformed outputs and **`0` grounded answers** (vs `1,050` grounded answers + `420` refusals for deterministic rules).
   - Confounded by a 48-token per-line cap, changed output format, and missing tool-arm test logs—needs controlled format/budget isolation before any transfer claim.

## Replay offline

```sh
python3 -B fails/saturated_surgery_and_transfer/replay.py
```
