# Failure: Reworked B2 Span Reader (Spurious Actions Fixed, Reachability Collapsed)

**What failed:** Reworking the internal action/argument reader (`r1_reader`, `policy_sys_L14`, 133K params) eliminated all spurious actions (`22 → 0`) and lifted registry triples (`1/16 → 5/16`), but overall exact actions barely moved (`46/80 → 47/80`) while **reachability pairs collapsed from `11/16` down to `2/16`**.

## Comparison (`summary_v2.json`)

| Arm | Exact actions | Registry triples | Reachability pairs | Spurious actions |
|---|---:|---:|---:|---:|
| Old frozen tap-15 (`r1_reader`) | 46/80 | 1/16 | 11/16 | 22 |
| Rework `policy_sys_L14` (fresh) | 47/80 | 5/16 | **2/16** | **0** |
| Rework `policy_sys_L14` (shuffled control) | 28/80 | 2/16 | 0/16 | 0 |
| Rework `vague_sys_L14` (fresh) | 33/80 | 0/16 | 1/16 | 0 |

Meanwhile, a deterministic prompt parser already solved the fresh panel (`80/80` / `16/16` triples; see [`history/README.md`](../../history/README.md)). Distinguish predicting what action is *required* from predicting what the model will *actually emit*.

## Replay offline

```sh
python3 -B fails/b2_reader_span/replay.py
```
