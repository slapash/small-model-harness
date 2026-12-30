# Reading and writing LFM3 states

This package contains the intervention code and **eight trained auxiliary checkpoints** (five standalone heads/writers plus three rank-8 FFN receiver LoRAs). The reader predicts an operation and two arguments. The two trained writers do different jobs: one carries a closed-vocabulary identity (`e3r_writer`, 12 training names); the other tries to convey a fact without knowing which answer is wanted (`rank16_fact_encoder`). `slot_patch.py` provides single-site residual write/swap/capture hooks for native-space slot transplants ([`working/slot_circuit`](../working/slot_circuit/README.md)). Neither changes the backbone weights.

| Interface | Implementation | What to load | What it demonstrates |
|---|---|---|---|
| Read hidden states during generation | [Taps](taps.py) · [cached decode](decode.py) | No parameters | Capture a prefix without changing its tokens. |
| Single-site residual transplant & swaps | [Slot patching](slot_patch.py) | No parameters | Frozen `LFM3-1.7B` solves [60/64 paired lookups](../working/slot_circuit/README.md) via block 0–2 slot writes and maps the blocks 6–22 binding circuit. |
| Open-vocab causal native-slot writers | [Slot writer](slot_writer.py) · [`load_slot_writer`](checkpoints.py) · [`load_universal_slot_writer`](checkpoints.py) | [`native_slot_writer`](weights/native_slot_writer.safetensors) (lowercase words) · [`universal_slot_writer_b2`](weights/universal_slot_writer_b2.safetensors) (mixed words/capitals/digits/code; 589,920 params each, **needs a refit** for other backbones/layers/domains; ~2s on GPU) | Frozen `LFM3-1.7B` achieves **128/128** (1-tok), **101/128** (same-suffix 2-tok→1-slot), **128/128** `hard` / **125–127/128** `soft` 2-step latent chaining, **29/32** `print(var)` linting, and **8/8** cached multi-token generation ([report](../working/native_slot_writer/README.md)). |
| Fit early-read probes | [Probes](probe.py) · [scoring](score.py) | Refit on your training records | At step eight, adding live hidden states tied the best comparison at [16/42](../history/probes.md). |
| Read intent and arguments (R1) | [Reader](reader.py) | [567,556 parameters](weights/r1_reader.safetensors) | Four candidates, two pointers. Separate trained head; rework regressed reachability ([`fails/b2_reader_span`](../fails/b2_reader_span/README.md)). |
| Append four native KV positions | [Cache operations](kv_native.py) | Supply a block; no trained weights needed | Fork a cache without adding tokens or advancing convolutions. |
| Supply a known identity (E3R) | [Gated KV writer](gated_kv.py) | [4,138,630 parameters](weights/e3r_writer.safetensors) | Closed 12-word hash ([256/256](../history/README.md) on trained names; collapses on open vocabulary: [`fails/e3r_open_vocab_collapse`](../fails/e3r_open_vocab_collapse/README.md)). |
| Supply a receipt (B4 E3) | [Rank-16 encoder and residual write](residual.py) | [69,664 parameters](weights/rank16_fact_encoder.safetensors) | [2/8 pairs](../history/receipts.md), tied with zero and noise. Plain text won with 6/8. |
| Receiver LoRA adapters (rank-8 FFN, BF16) | [`load_receiver_lora`](checkpoints.py) | [`receiver_text17`](weights/receiver_text17.safetensors) · [`receiver_mixed17`](weights/receiver_mixed17.safetensors) · [`receiver_mixed41`](weights/receiver_mixed41.safetensors) (5.60M params each) | `text17` (visible-only) and `mixed17`/`mixed41` (8-name E3R + visible). All three achieve 64/64 on native `slot2` lookup and `text17`/`mixed17` reach 56–60/64 on unseen `check`, while E3R fails on unseen names ([`fails/e3r_open_vocab_collapse`](../fails/e3r_open_vocab_collapse/README.md)). |

## Run without a pretrained model

From the repository root, `python -B scripts/verify` checks hashes, tensor names, dimensions, types and byte ranges with the standard library. For the actual forward passes, use a separate environment. The [tested versions](requirements.txt) use Python 3.14; a CPU build of PyTorch is sufficient.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r internals/requirements.txt
python -B -m unittest internals.test_internals -v
python -B -m internals
```

After installation both commands run offline. The [demo](__main__.py) loads all three trained heads. It uses synthetic token IDs and **random**, full-width LFM3 layers, remapping the tap and write sites to fit six layers. It checks three reader output shapes and measures how much each writer changes the logits. The [tests](test_internals.py) also run a narrow 24-layer hybrid model, compare masked and unmodified attention, verify cache isolation, fit all nine probe conditions and take a distillation step. These checks test the implementation, not the original accuracy figures.

## Use a local LFM3-1.7B model

The [original backbone](https://huggingface.co/LiquidAI/LFM3-1.7B) is **not** in this repository. The E3R experiment recorded revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`. This port uses the native Transformers 5.24.1 LFM3 implementation (`cache`, `g_proj`), not remote Python code, GGUF or an API endpoint. Use one sequence, one device, eager attention and exclusive access to the model during hooks. Inputs below are unpadded. All block indices are zero-based.

```python
import torch
from transformers import AutoTokenizer, Lfm3ForCausalLM
from internals.checkpoints import load_reader, load_encoder, load_writer

path = 'path/to/local/LFM3-1.7B'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
model = Lfm3ForCausalLM.from_pretrained(
    path, local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation='eager',
    dtype=torch.float32,
).to(device).eval().requires_grad_(False)
emb = model.get_input_embeddings().weight
reader, encoder, writer = load_reader(device), load_encoder(device), load_writer(device)
```

### Read a prefix

Both generation helpers retain a final stop token in the returned IDs but omit it from the decoded text.

Pass the token IDs of the complete formatted prompt. `ends` contains the four zero-based positions of the last subtokens of the candidate names in candidate order (`last_name`). Supply the model's stop IDs. R1 tap 15 counts the embedding as site zero: use the output of block 14. The reader subtracts the saved query and candidate means internally.

```python
from internals.decode import generate_with_taps
from internals.reader import R1_INTENTS

@torch.no_grad()
def read_prefix(prompt_ids, ends, stop_ids):
    trace = generate_with_taps(model, prompt_ids, stop_ids, lambda i: tok.decode([i]),
                               max_new_tokens=8, span_token_indices=ends)
    start = trace.snapshots[0]
    q = torch.as_tensor(start.hidden_by_site['layer_14'], device=device)
    c = torch.as_tensor(start.span_by_site['layer_14'], device=device)
    op, a1, a2 = reader(q, c)
    return R1_INTENTS[op.argmax().item()], a1.argmax().item(), a2.argmax().item(), trace
```

Argument indices 0–3 refer to the supplied candidates; 4 means absent. A prediction is not permission to execute a tool. The default tap schedule is 0 (prefill), 1, 4, 8, 16 and 32. A stop before a scheduled position can leave that snapshot absent.

For **E1**, `make_feature_record` freezes the features for one row, site and step. `evaluate_e1_surface` fits the relation and candidate heads and the shuffled/random controls. See the [working fixture](test_internals.py) for label keys and array layout. Keep inventories separate across splits, share the same prefix across comparisons, and never put labels in features. Even the lexical comparison uses prefill candidate vectors for binding. A site selected on development data is not a held-out result. The historical E1 fits are not bundled as checkpoints.

### Write a receipt once

Use `trace.snapshots[8].prefix_token_ids` only if step eight was reached. The encoder sees the receipt alone. The intervention changes the output of block 10 at a single newline position; the hook is removed before continuation. This is a residual write, **not** a KV append.

```python
from internals.residual import generate_e3_forked

@torch.no_grad()
def receipt_forks(prefix, receipt, stop_ids, limit=16384):
    ids = tok.encode('\n[RECEIPT] ' + receipt, add_special_tokens=False)
    carrier = tok.encode('\n', add_special_tokens=False)[-1]
    delta = encoder(emb[ids])
    def run(mode, **kwargs):
        return generate_e3_forked(model, prefix, carrier, stop_ids, lambda i: tok.decode([i]),
                                  max_new_tokens=limit, mode=mode, **kwargs)
    return {
        'carrier': run('carrier_only'),
        'text': run('compact_text', compact_text_ids=ids),
        'internal': run('internal_delta', delta_vec=delta),
        'zero': run('internal_delta', delta_vec=torch.zeros_like(delta)),
    }
```

Each fork rebuilds its own cache and returns token IDs, text and stop reason. Check for length cutoffs. For counterfactual tests keep targets fixed when swapping receipts. `distillation_step` trains only the encoder against the teacher's next-token distributions over a shared suffix. The archived fit used 32 synthetic receipts, 12 epochs, seed 17, up to 16 suffix tokens, AdamW (learning rate 0.003, weight decay 0.01) and a delta norm bound of 12. Lower training KL did not translate to better answers.

### Write gated side memory

The GRU consumes the tokenized identity, including a leading space. It emits four key/value slots per full-attention block (2, 6, 10, 14, 18, 22). Attention blends the native result `a` and the augmented result `b` as `a + gain * (b - a)`. Only normal tokens enter the native cache. Prefill all but the final token before enabling the bank.

```python
from internals.gated_kv import memory_bank

@torch.no_grad()
def identity_logits(prompt_ids, identity, masked=False):
    x = torch.tensor([prompt_ids], device=device)
    cache = model(x[:, :-1], use_cache=True).cache
    slots = writer(tok.encode(' ' + identity, add_special_tokens=False), emb)
    valid = torch.full((4,), not masked, dtype=torch.bool, device=device)
    with memory_bank(model, slots, writer.gains(), valid=valid):
        return model(x[:, -1:], cache=cache, use_cache=True).logits[0, -1]
```

Pass padding masks to the model, not directly to attention layers. The gated hook accepts `None` or a 4D per-query mask `[1, 1, queries, keys]` (boolean or additive). Use a fresh cache per arm. Keep subsequent decode steps inside the context if the bank should remain active. An all-false mask bypasses the intervention entirely. This checkpoint is **not** a native-cache message generator.

### Append native KV positions instead

For a short prefilled hybrid cache, `kv_native.extend(cache, block, snap)` returns a copy with a block of shape `[batch, attention_layers, 2, kv_heads, 4, head_dim]` appended in cache layer order (K then V). `snap = kv_native.snapshot(cache)` enables bitwise checks. Stay below the sliding-window boundary, including the suffix. A zero block still occupies four positions; it is not a no-op.

```python
from internals import kv_native

@torch.no_grad()
def donor_logits(prefix, donor, suffix):
    # donor contains exactly four token IDs. Use a disjoint donor as a control.
    def batch(ids):
        return torch.tensor([ids], device=device)
    base = model(batch(prefix), use_cache=True).cache
    snap = kv_native.snapshot(base)
    source = kv_native.realize(model, base, emb[batch(donor)], snap)
    block = kv_native.slots(source)
    return kv_native.inject(model, base, block, batch(suffix), snap)
```

Copying KV alone leaves the convolution state unchanged. `kv_native.replay` additionally reconstructs the convolution state to check exact agreement with a native continuation. It is an instrumentation test, not a learned intervention.

## Checkpoint provenance

The repository's MIT license covers the eight auxiliary weight files (`r1_reader`, `e3r_writer`, `rank16_fact_encoder`, `native_slot_writer`, `universal_slot_writer_b2`, `receiver_text17`, `receiver_mixed17`, `receiver_mixed41`), not the separately obtained backbone. A clone can verify the exported files and run the modules. Repeating the source-to-export comparison requires the original training checkpoints and runners, which are not included.

The [manifest](weights/manifest.json) lists original checkpoint basenames and hashes, exported SHA-256 digests, tensor names, shapes, dtypes (`F32` for the five heads/writers, `BF16` for the three rank-8 FFN receiver LoRAs), and parameter counts. The [loaders](checkpoints.py) validate the file, check finite tensors, and restore strict state dictionaries. Calibration buffers (`q_mean`, `c_mean` for R1; `mu`, `prev`, `target`, `gain`, `lag`, `s`, `scale` for both slot writers) are stored in the safetensors files and excluded from trainable parameter counts. **Note:** `native_slot_writer.safetensors` and `universal_slot_writer_b2.safetensors` are calibrated specifically for `LFM3-1.7B` revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5` block 2 and **need a refit** (`fit_slot_writer` in `slot_writer.py`, ~2s on GPU) for any other backbone revision, target layer, or domain/multi-word vocabulary. No pickled objects, base-model embeddings, optimizer states or training examples are needed. The release checks compared exported tensors bit-for-bit against the original states and compared forward outputs on matching inputs. That is a conversion check, not a rerun of the studies.
