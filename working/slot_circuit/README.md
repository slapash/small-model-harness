# Native-Slot Argument Transplant & Lookup Circuit

**Core finding:** Frozen `LFM3-1.7B` **already** connects an internal name representation to a lookup operation (**60/64 pairs** vs **61/64** visible text, **0/64** E3R KV bank) with **zero LoRA training**, provided the vector lands in **native residual space at the argument token slot (`blocks 0–2`)**.

Furthermore, when a LoRA makes the unseen `check` (Y/N) prompt readable visibly (`59/64`), the **exact same static block 0–2 vector** transfers zero-shot across both **unseen names** and an **unseen operation** (`56–60/64`), even for `text17` which never saw any latent memory training.

Reusable PyTorch hook primitives live in [`internals/slot_patch.py`](../../internals/slot_patch.py).

## Experimental setup

- **Stimuli:** 16 fresh single-token names (`pencil`, `rabbit`, ..., `coffee` replacing 2-token `kettle`), 8 disjoint pairs × 2 row orders × 2 A/B mappings × 2 phrasings = 64 sensitive pairs (32 complete 4-answer remaps) + 64 explicit override pairs.
- **Donor vector:** Single forward pass of `"The object is NAME"` (no table, candidates, operation, or answer), capturing the last token's residual after block `j`.
- **Intervention:** Replace only the neutral `' item'` token residual at block 2 (`slot2`, or block 0 `slot0`), leaving every other activation from the recipient untouched. Uncached BF16 SDPA, native unrestricted next-token argmax (`enable_thinking=False`).
- **Controls:** Visible text, blank (`item`), opposite-twin donor, terminal cue injection (`cue`), neutral-relative `delta`, E3R KV `bank`, and 16-way reference `dictionary` decode of E3R at block 2.

## Results (replayed offline from `results/*.json`)

### 1. Lookup (`A/B`, 64 pairs / 32 complete 4-answer remaps / 64 overrides)

| Arm | Visible text | Native `slot2` | Native `slot0` | Neutral `delta` | E3R `bank` | 16-way E3R `dictionary` |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen LFM3** | 61/64 (29) | **60/64 (28)** | **60/64 (28)** | 56/64 (25) | 0/64 | 9/64 (32/128 read) |
| **`text17` (text-only LoRA)** | 64/64 (32) | **64/64 (32)** | **64/64 (32)** | 64/64 (32) | 2/64 | 19/64 |
| **`mixed17` (8-name E3R LoRA)** | 64/64 (32) | **64/64 (32)** | **64/64 (32)** | 64/64 (32) | 9/64 | 20/64 |

All three arms scored `64/64` on overrides and `0/64` on blank and opposite-donor controls. Depth sweep on frozen lookup: `slot0 = 60`, `slot2 = 60`, `slot6 = 15`, `slot10 = 3`, `slot14..23 = 0`; injecting at the final prompt position (`cue`) scored `0/64` (`64/64` invalid).

### 2. Unseen operation (`check` Y/N: *"Is `item` assigned to A/B?"*, 64 pairs)

| Arm | Visible text | Native `slot2` | Native `slot0` | E3R `bank` | Note |
|---|---:|---:|---:|---:|---|
| Frozen LFM3 | 13/64 | 16/64 | 11/64 | 0/64 | **Invalid:** visible baseline below 48/64 gate (see [`fails/slot_broken_prompts`](../../fails/slot_broken_prompts/README.md)) |
| **`text17`** (never trained on `check` or memory) | 59/64 (27) | **56/64 (24)** | **60/64 (28)** | 4/64 | Zero-shot unseen operation + unseen names |
| **`mixed17`** (never trained on `check` or fresh names) | 59/64 (28) | **60/64 (29)** | **58/64 (27)** | 0/64 | Zero-shot unseen operation + unseen names |

### 3. Causal lookup circuit on frozen LFM3 (`112` rows across `28` complete quartets)

Swapping the argument slot (`arg`), full-attention output at the final cue (`att`), or the final cue residual across XOR-1 (other name), XOR-8 (other mapping), and XOR-9 (both):

| After block | `arg` flip | `att` flip | No transfer (`000`) | Follows name (`101`) | Follows answer (`110`) |
|---:|---:|---:|---:|---:|---:|
| 3 | **112** | — | 112 | 0 | 0 |
| 6 | **104** | 0 | 109 | 0 | 0 |
| 9 | **9** | — | 110 | 0 | 0 |
| 10 | 11 | 4 | 108 | 1 | 0 |
| 12 | 3 | — | 44 | **44** | 0 |
| 13 | 2 | — | 36 | **49** | 0 |
| 14 | 2 | **72** | 7 | 16 | 23 |
| 18 | 3 | 0 | 7 | 16 | 22 |
| 22 | 0 | **48** | 0 | 0 | **112** |

**Takeaway:** The argument is read out of the `' item'` slot between blocks 6 and 9, carried at the final prompt position as an **unbound name** through blocks 12–13, and bound to the table's letter by full-attention blocks **14** and **22**.

## Scope and limits

- This proves the **receiver circuit exists natively** inside frozen LFM3-1.7B, and explains why earlier E3R open-vocabulary failures came from the 12-word KV writer rather than the backbone (see [`fails/e3r_open_vocab_collapse`](../../fails/e3r_open_vocab_collapse/README.md)).
- The donor vector here came from the model's own forward pass on `"The object is NAME"`; it is not yet a learned open-vocabulary external writer, nor a cached-generation system.
- The 4th planned arm (`mixed41`) was intentionally cut to save GPU time after `frozen`, `text17`, and `mixed17` settled the question. The failed `loop` two-hop prompts from the same run are archived in [`fails/slot_broken_prompts`](../../fails/slot_broken_prompts/README.md).

## Replay offline

```sh
python3 -B working/slot_circuit/replay.py
python3 -B -m unittest discover -s working/slot_circuit -v
```
