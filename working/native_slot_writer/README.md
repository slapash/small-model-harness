# Open-Vocabulary Native-Slot Writer (Zero Receiver LoRA)

**Core finding:** Following [`working/slot_circuit`](../slot_circuit/README.md) and retiring the 12-word `e3r_writer`, a **589,920-parameter external writer** ([`internals/slot_writer.py`](../../internals/slot_writer.py)) trained in ~2 seconds on 6,144 words (**zero lookup labels, zero receiver LoRA, completely frozen `LFM3-1.7B`**) transfers zero-shot to **held-out unseen 1-token and 2-token words** on a gated matching-line completion lookup task.

## 1. Downstream Lookup Transfer (64 unseen 1-tok + 64 unseen 2-tok words, 128 pairs each)

Training used 3,072 1-token + 3,072 2-token English words (128 val each) predicting native post-block-2 residuals of `"The object is WORD"` from frozen input embeddings alone. Held-out 1-token test IDs never appeared in training or validation (not even as subword pieces).

| Input → patched positions | Visible | Native oracle | Blank | Raw embedding skip | Affine skip | **Learned writer** | Wrong-donor reversals | Complete 8-answer tables |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 token → 1 slot** | 128/128 | 128/128 | 0/128 | 36/128 | 13/128 | **128/128** | **128/128** | **32/32** |
| **2 tokens → 1 slot** | 128/128 | 128/128 | 0/128 | 28/128 | 64/128 | **121/128** | **121/128** | **28/32** |
| **2 tokens → 2 slots** | 128/128 | 128/128 | 0/128 | 21/128 | — | **128/128** | **128/128** | **32/32** |

## 2. Open-Vocabulary Identity Recovery (separate from downstream lookup)

| Diagnostic (exact words / 64) | 1-token | 2-token |
|---|---:|---:|
| Final state → nearest of 16 native states | 62/64 | 33/64 |
| Final state → nearest of **24,040** native states | **43/64** | **0/64** |
| All positions → nearest of 16 native spans | 62/64 | 47/64 |
| All positions → same-length native pool (`7,613` / `16,427`) | 43/64 | 15/64 |
| All positions → full 128,000 embedding vocabulary (cosine) | **64/64** | **64/64** |

**Important distinction:** Downstream utility (`121/128`) does **not** imply lossless 2-token compression into one slot (`0/64` in the 24,040-word pool). Because no pair of words in a test table shared a final subword piece, suffix matching remains a possible shortcut for 2-token→1-slot and must be tested with same-suffix distractors.

## 3. Repaired Visible Operation Gates (`nativeA30` → `nativeBcopy30`)

- **Check (list-membership Y/N, `check-2`):** Passed **`48/48` pairs** on old names and **`64/64` pairs** on fresh names on **frozen** `LFM3-1.7B` (fixing the broken `13/64` phrasing in [`fails/slot_broken_prompts`](../../fails/slot_broken_prompts/README.md)).
- **Stage 2 (`A:X/B:Y` and `A:Y/B:X` via matching-line completion, `stage2-16`):** Passed **`8/8`** (`4/4` pairs, both mappings and orders).
- **Direct 2-hop (without thinking/training):** Failed across all 8 tested phrasings (best: `43/64` answers, `18/32` pairs, `12` invalid tokens).

## Scope & Caveats

- **Completion format:** The passing visible lookup used matching-line completion with an assistant prefix (`- <key>:` / `- item:`), because two earlier natural-language diverse-word layouts failed their 90% per-cell visible gates (`66/128` & `72/128`; `88/128` & `103/128`) and were correctly gated out with zero fitting.
- **Uncached 1-step BF16 SDPA:** Cached multi-token generation and multi-word structured facts (>2 tokens) remain open next steps.
- **Checkpoint bundled (needs a refit for new setups):** Exported tensor-only checkpoint lives at [`internals/weights/native_slot_writer.safetensors`](../../internals/weights/native_slot_writer.safetensors) (converted from `slot.pt`, source SHA-256 `c9b0634dc395a622027a29aaa76ee237ee6feadafcfa4643614180a097577086`, 589,920 learned parameters + calibration buffers; loader `load_slot_writer()` in [`internals/checkpoints.py`](../../internals/checkpoints.py)). Because its ridge-calibrated affine skip and MLP target the exact block-2 residual space of `LFM3-1.7B` revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5` on 1–2 token words, **it needs a refit** (`fit_slot_writer` in [`internals/slot_writer.py`](../../internals/slot_writer.py), ~2 seconds on GPU) for any other backbone revision, target layer, or multi-word/domain vocabulary.

## Replay offline

```sh
python3 -B working/native_slot_writer/replay.py
python3 -B -m unittest discover -s working/native_slot_writer -v
```
