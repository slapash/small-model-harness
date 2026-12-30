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

## 4. Follow-Up Edge Evaluation (`edge_probe_report.json`, frozen `LFM3-1.7B` + frozen `native_slot_writer.safetensors`)

Tested the **exact same frozen 590K checkpoint** (zero retraining, zero receiver LoRA) beyond 1-step matching-line lookup:

| Follow-up test | Visible | Native oracle | Blank / Raw | **Frozen writer** | Wrong reversals | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Same-suffix 2-tok → 1 slot** (`worthless`/`hapless`, 128 pairs) | 128/128 | **128/128** | 0 / 0 (`suffix_only = 0`) | **101/128** | 101/128 | **Pass** — rules out suffix-matching shortcut |
| **Same-suffix 2-tok → 2 slots** (128 pairs) | 128/128 | 128/128 | 0 / 12 | **128/128** | 128/128 | **Pass** |
| **Unseen NL `check-2` Yes/No** (no assistant prefill, 64 pairs) | 63/64 | 61/64 | 0 / 2 (`affine = 0`) | **54/64** | 54/64 | **Pass** — transfers outside completion format |
| **Cached multi-token free generation** (8 unseen words × 12 steps) | **8/8** echo (`94/96` cache match) | — | **0/8** blank | **8/8** echo (**`95/96`** cache match) | — | **Pass** — stock-equivalent hybrid cache parity (`max diff 0.516` vs stock `0.492`) |
| **2-step latent chaining** (`lookup → stage2-16`, 128 pairs) | 128/128 (`step1 = 126/128`) | — | 0 | **0/128** (`oracle_writer_stage2 = 0`) | 0 | **Fail (OOD symbol gap)** — writer trained only on lowercase 4–11-char words, never `' A'`/`' B'` |
| **Code `print( var )` defined check** (32 pairs) | 24/32 (75%) | 18/32 | 0 / 0 | **0/32** | 0 | **Fail (code-context shift)** — fixed below |

## 5. Universal Mixed-Symbol Refit (`universal_fix_report.json` — Fixes Both Failures!)

Refitting `NativeSlotWriter` (`589,920` params, ~2s on T4) on **6,703 mixed tokens** (lowercase words + 559 diverse capitals, digits, and short code identifiers, **strictly holding out `' A'`, `' B'`, `' X'`, `' Y'` and all 112 test words**) plus a gated `print( var )` prompt (`defined_list_print`, `16/16` dev → `31/32` held-out test visible) fixed **both** failures with zero regression:

| Benchmark (strictly held-out words & `' A'`/`' B'`/`' X'`/`' Y'`) | Old lowercase writer | Universal **block 0** | Universal **block 2** (`universal_slot_writer_b2.safetensors`) | Visible ceiling |
|---|---:|---:|---:|---:|
| **2-step `hard` latent chaining** (`lookup → stage2`, 128 pairs) | 0/128 | 126/128 | **128/128 (100%)** | 128/128 |
| **2-step `soft` continuous chaining** (`softmax(z1)@W_emb → writer`, 128 pairs) | 0/128 | **127/128 (99.2%)** | **125/128 (97.7%)** | 128/128 |
| **Code `print( var )` defined check** (16 unseen var pairs = 32 pairs) | 0/32 | 28/32 (87.5%) | **29/32 (90.6%, 29/32 rev)** | 31/32 |
| **Unseen NL `check-2` Yes/No** (no prefill, 64 pairs) | 54/64 | 52/64 | **54/64 (84.4%)** | 63/64 |
| **Same-suffix 2-tok → 1 slot** (`worthless`/`hapless`, 128 pairs) | 101/128 | 70/128 | **101/128 (78.9%)** | 128/128 |
| **Same-suffix 2-tok → 2 slots** (128 pairs) | 128/128 | **128/128** | **128/128 (100%)** | 128/128 |

- **Mechanistic insight:** Block 2 dominates 2-token→1-slot compression (`101/128` vs block 0 `70/128`) because blocks 0–2 short-conv layers fuse prefix + suffix into the final token; absolute slot replacement outperforms neutral-relative `delta` at block 2 (`29/32` vs `0/32` on code linting; `125/128` vs `0/128` on soft chaining), whereas block 0 supports both absolute (`127/128`) and delta (`125/128`).
- Bundled universal checkpoint: [`internals/weights/universal_slot_writer_b2.safetensors`](../../internals/weights/universal_slot_writer_b2.safetensors) (`load_universal_slot_writer()`, SHA-256 `10c77d23929e9763f606eb404113842f00ff6c195a02034087c8f610ea005f66`, **needs a refit** for other backbones/layers).

## Scope & Caveats

- **Completion format:** The passing visible lookup used matching-line completion with an assistant prefix (`- <key>:` / `- item:`), because two earlier natural-language diverse-word layouts failed their 90% per-cell visible gates (`66/128` & `72/128`; `88/128` & `103/128`) and were correctly gated out with zero fitting.
- **Uncached 1-step BF16 SDPA:** Cached multi-token generation and multi-word structured facts (>2 tokens) remain open next steps.
- **Checkpoint bundled (needs a refit for new setups):** Exported tensor-only checkpoint lives at [`internals/weights/native_slot_writer.safetensors`](../../internals/weights/native_slot_writer.safetensors) (converted from `slot.pt`, source SHA-256 `c9b0634dc395a622027a29aaa76ee237ee6feadafcfa4643614180a097577086`, 589,920 learned parameters + calibration buffers; loader `load_slot_writer()` in [`internals/checkpoints.py`](../../internals/checkpoints.py)). Because its ridge-calibrated affine skip and MLP target the exact block-2 residual space of `LFM3-1.7B` revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5` on 1–2 token words, **it needs a refit** (`fit_slot_writer` in [`internals/slot_writer.py`](../../internals/slot_writer.py), ~2 seconds on GPU) for any other backbone revision, target layer, or multi-word/domain vocabulary.

## Replay offline

```sh
python3 -B working/native_slot_writer/replay.py
python3 -B -m unittest discover -s working/native_slot_writer -v
```
