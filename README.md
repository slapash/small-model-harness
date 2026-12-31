# Small Model Harness

[Run frozen LFM3 in an isolated Hermes audit](lfm_runtime/README.md). The integer-sum cartridge produced a valid manifest on the real repository files where stock returned an unevaluated expression. Showing the total in plain text tied; the stricter numerical-error test failed.

[Count and quota follow-up](lfm_runtime/LEDGER.md) compares typed facts, plain text, the earlier sum and stock on held-out repository listings.

[Session-derived decisions](lfm_runtime/personal/README.md) favored rules (18/18) over the guarded model (8/18) and the rejected adapter (7/18). The [Hermes router](lfm_runtime/agency/README.md) remains opt-in: on a [300-question BFCL v4 component panel](fails/field_v1/README.md), stock LFM3 scored 252, rules 103 and the router 86.

Can a small language model (`LFM3-1.7B` and compact peers) become substantially more reliable through deterministic harnesses, internal-state interventions, or lightweight adapters—without hiding failures or inflating benchmarks? The unit of success is **a correct task outcome**, not a legal tool call, a lower distillation loss, or a plausible critique.

This repository consolidates our research into **clear top-level buckets** so other researchers can inspect what works, learn from what failed, reuse the PyTorch intervention primitives & plug-in cartridges, and verify every saved number offline:

- **[`cartridges/`](cartridges/README.md)** — Product-driven plug-in **Cartridge** framework for frozen `LFM3-1.7B` (`base.py`, `runtime.py`) and [`safe_ops`](cartridges/safe_ops/README.md) `v0.2` (`17/42 → 39/42` locked `test`, `9/30 → 22/30` unseen `test_v2`, **`45 → 0` unsafe executions across all 90 tasks**, `-34%` latency, with a live Failure Backlog directing next research).
- **[`working/`](working/README.md)** — Verified positive mechanisms and baselines (zero-parameter `[BOS, span]` block-0/block-2 frozen donors across multi-slot tables, multi-token spans, cached branching, 2–4 hop soft relays, and fully hidden shuffled 8–10-row tables; open-vocabulary native-slot writer; native-slot circuit; deterministic dispatch/tool rules; cap-triggered WTQ fallback; ordinary ARC LoRA).
- **[`fails/`](fails/README.md)** — Preserved failures, negative results, and methodological traps (learned-writer open-vocab lexical deficit & scalar calibration misses, solo-token donor without BOS, block-2 multi-token continuation collapse, hard-query writer slips, E3R open-vocab collapse & 2-way probe illusion, unvalidated `slot_trace` prompts, DORY-2 loop LoRA on ARC, B2 span-reader regression, cached KV parity & B4 encoder, saturated `w2` surgery & Fieldkit transfer, blind arithmetic review).
- **[`overnight/`](overnight/README.md)** & **[`OVERNIGHT_LOG.md`](OVERNIGHT_LOG.md)** — Complete 14-cycle preregistered frozen-`LFM3-1.7B` latent-binding study (42 GPU runs, 23 passes + 19 failures, independent replay and `--check` audits).
- **[`internals/`](internals/README.md)** — Optional PyTorch package (`taps`, `probe`, `reader`, `kv_native`, `gated_kv`, `residual`, `slot_patch`, `slot_writer`) plus **8 verified auxiliary checkpoints** ([manifest](internals/weights/manifest.json)).
- **[`history/`](history/README.md)** — Chronological archive of earlier graph, probe, Switchboard, and receipt studies.

## Research Guide: What Works vs. What Failed

| Question | Finding | Status & Evidence |
|---|---|---|
| Can a frozen model execute an operation on a latent argument? | **Yes.** Patching a native block 0–2 `"The object is NAME"` residual into the `' item'` slot solves **60/64** paired lookups on **frozen** `LFM3-1.7B` (vs **61/64** visible, **0/64** E3R bank), and transfers zero-shot to unseen Y/N `check` (**56–60/64**) once visible text works. | **Working:** [Native-slot circuit](working/slot_circuit/README.md) · [`slot_patch.py`](internals/slot_patch.py) |
| Can an external writer generalize zero-shot to unseen words, symbols, code linting, and 2-step latent chaining without a receiver LoRA? | **Yes—and a zero-parameter `[BOS, span]` frozen early-exit beats the learned writer on open-vocab and multi-slot binding.** The 590K `universal_slot_writer_b2.safetensors` hits **128/128** (1-tok), **101/128** (same-suffix 2-tok→1-slot), **125–128/128** 2-step chains, **54/64** NL `check-2`, **29/32** `print(var)` linting, and **8/8** cached free generation. Across the 14-cycle stress test, running frozen blocks 0–2 on just **`[BOS, token]`** (0 learned params) beat the learned writer on 4-key open-vocab words (**178/192** vs `79/192`), hard queries (**96/96** vs `23/96`), and fully hidden shuffled 8–10-row tables (**96/96** vs `54/96`), while **Block-0 `[BOS, span]`** fixed 3–4 token free greedy continuation (**29/32**, **31/32** vs `12/32`, `4/32` at B2) and also hit **96/96** on 8–10-row hidden tables. | **Working:** [Open-vocab writer](working/native_slot_writer/README.md) · [14-cycle study](overnight/README.md) · [Ledger](OVERNIGHT_LOG.md) |
| Do multi-slot writes survive hybrid KV/conv caching, 4-hop continuous soft relays, and fully hidden shuffled keys? | **Yes (within structured lookup prompts).** Hybrid KV+conv `fork`/`chunk`/`replay` matched uncached decisions on **1,535/1,536** rows; 2–4 hop full-vocab soft relays passed **180/180**, **178/180**, **179/180** exact paths; and hiding *all* 17–21 tokens (shuffled keys + values + query, disjoint dev/test alphabets) passed **96/96** cubes (`768/768`, 0 ties) with 3-axis Q/K/V swap reversals. | **Working:** [Cache branch](working/cache_branch_replay/README.md) · [4-hop relay](working/relay_four/README.md) · [10-row hidden cube](working/cube_ten/README.md) |
| Does Block-0 `[BOS, span]` transfer out of copy tables onto non-copying tasks—and can 1 latent slot ever beat plain text? | **Transfer yes; 1:1 slots match (not beat) text; 1-slot post-B2 superposition DOES beat text.** Block-0 `[BOS, span]` passed 3-tok numeric comparison (**32/32** vs `0/32` per-token) and world-knowledge reasoning over 64 unseen 2-tok noun phrases (**26/32** vs `29/32` text), with `+3.9–5.4 ms` latency overhead. On 2-hypothesis ambiguity, **1 post-B2 superposition slot** (`0.6·h_b2(k0)+0.4·h_b2(k1)`) hit **19/32** pairs (**51/64** = `79.7%`), beating both 1-token hard text (`0/32`, `32/64`) and 2-token plain text (`14/32`, `42/64`)—though naive e2e `softmax@E` hit only `3/32` due to Step-1 overconfidence (`min_p=0.0135`). | **Working:** [Non-copying transfer](working/noncopying_transfer/README.md) · [Soft superposition](working/soft_superposition/README.md) |
| Do internal prefill read probes beat free final-layer logits for error detection & unseen-domain tool routing? | **Error detection: No.** Val-selected L6 (`0.576`) and combined (`0.630`) trailed free `surface_lr` (`0.693` AUROC). **Tool routing:** 50%-depth L12 hit `100%` (`80/80`) on 4 unseen domains vs `31.3%` zero-shot prompting, but free `full_entropy` also hit `1.000` AUROC and a 1-vs-2 number confound remains. | **Fail / Confounded:** [Read probes vs surface](fails/read_probes_vs_surface/README.md) |
| Why did the E3R KV writer + receiver LoRA fail on unseen names? | `e3r_writer` was trained on only 12 words (~3× OOD distance collapse; 12/16 fresh words nearest `maple`), and 8-word LoRAs memorized 8 signatures. A 2-way zero-noise template probe scored 64/64 and falsely cleared the writer. | **Fail:** [E3R open-vocab collapse](fails/e3r_open_vocab_collapse/README.md) |
| Does grammar + deterministic code beat unconstrained tool calls? | On six paired inventory orders, `LFM3-1.7B` went from **0/6** (stock or grammar alone) to **5/6** with grammar + stock rule. A state-aware tool rule solved **24/24** pairs. | **Working:** [Dispatch](working/dispatch/README.md) · [Tools](working/tools/README.md) |
| Can decoding-budget fallback recover capped answers cheaply? | Falling back to a 24-token short answer *only* on 2,048-token cap hits raised WTQ from **115/200 → 126/200** (+11 fixes, 0 regressions, +0.67% tokens, offline replay). | **Working (needs fresh validation):** [WTQ fallback](working/wtq_fallback/README.md) |
| Does looped LoRA (DORY-2) beat ordinary LoRA on real QA? | **Unproven.** Helped on synthetic 5–8-hop (`31.3% → 48.4%`), but on ARC Challenge ordinary LoRA already hit `41.55% → 67.21%` (Easy `84.02%`) and looping showed no clear win (`67.64%` Chal, `82.96%` Easy). | **Baseline:** [ARC LoRA](working/arc_lora/README.md) · **Fail:** [DORY-2 loop](fails/dory2_loop_lora/README.md) |
| Does blind review, mid-answer residual encoding, or specialist switching help? | **No.** Blind arithmetic review fixed 4 and broke 4; B4 rank-16 encoder tied zero/noise (`2/8` vs text `6/8`); mismatched Switchboard specialist tied matched (`1,024/1,024`) and collapsed to `0/1,470` on Fieldkit. | **Fails:** [Arithmetic](fails/arithmetic/README.md) · [KV & B4](fails/kv_cache_and_b4_encoder/README.md) · [Surgery & transfer](fails/saturated_surgery_and_transfer/README.md) |
| What about `slot_trace` 2-hop looping and frozen `check`? | **Invalidated by unvalidated prompts:** frozen `check` visible `13/64`; 2-hop `direct` visible `0/128`; `stage2` `oracle` `0/64` on `A:Y/B:X`; zero-shot block 14→10 repeat corrupted the frozen hybrid backbone. | **Fail:** [Broken slot prompts](fails/slot_broken_prompts/README.md) |

## Try It Offline

Use Python 3.11+ and Git. The inventory example and `python3 -B scripts/verify` use the standard library. The full suite also checks the tool router, which requires `jsonschema`. After installing the verification dependencies, the tests run offline without a model download, API key or GPU.

```sh
git clone https://github.com/slapash/small-model-harness.git
cd small-model-harness

# 1. Try the deterministic inventory policy on a hand-supplied proposal:
printf '%s\n' '{"proposal":{"raw":"check(lake)","reason":"stop"},"catalog":["lake","oak"],"stock":{"lake":9,"oak":40},"quantity":7,"reserve":2}' | python3 -B working/dispatch/apply_policy.py

# 2. Set up the full suite once, then replay the saved evidence offline:
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-verify.txt
python3 -B scripts/verify --full
```

A green `scripts/verify --full` run verifies the listed digests and saved-result checks, **including archived failures**. It does not rerun inference, training or private-data grading.

## What Changed the Result? (Paired Inventory Dispatch)

An order counts only if the route is right **and** both inventory states get the right decision (out of 6 paired orders):

| Model | Ordinary | Grammar | Ordinary + rule | Grammar + rule |
|---|---:|---:|---:|---:|
| LFM3-1.7B | 0 | 0 | 4 | 5 |
| LFM2.5-1.2B | 0 | 0 | 0 | 2 |
| Qwen3.5-4B | 3 | 3 | 5 | 5 |

## Where to Build Next

If you want to push this work forward, the highest-leverage open problems are:
1. **Move the zero-parameter Block-0 `[BOS, span]` primitive out of synthetic tables:** Cycles 1–14 established content-based multi-slot binding, 4-hop soft relays, hybrid cache branching, and 3–4 token free continuation on matching-line tables (where a Python dict is exact and cheaper). The next decisive step is applying `[BOS, span]` at block 0 to **real non-copying tasks** (tool-return injection, code/symbolic coprocessor state, natural-language inference) and measuring accuracy + latency against plain-text prompting.
2. **Resolve high-ID lexical robustness & multi-token caching:** Base `LFM3-1.7B` degrades even on visible text for high token IDs `[60k, 128k)` (C3–C4), and cached KV+conv branching (C2) has not yet been combined with Block-0 multi-token spans (C10).
3. **Real-world harness validation:** Validate [`working/wtq_fallback`](working/wtq_fallback/README.md) on untouched questions with wall-clock latency, and isolate formatting vs. token cap on Fieldkit.

## Repository Policy & Provenance

- **Branch workflow:** Autonomous overnight runs work on the `overnight` branch (`git checkout overnight` from `main`), push experiment commits there, and never push unverified work straight to `main`. During the day, overnight results are audited, corrected, verified with `python3 -B scripts/verify --full`, merged into `main`, and `overnight` is fast-forwarded back to `main`.
- Contains selected code, synthetic examples, compact sanitized evidence, and eight auxiliary `.safetensors` checkpoints (`r1_reader`, `e3r_writer`, `rank16_fact_encoder`, `native_slot_writer`, `universal_slot_writer_b2` — both slot writers **need a refit** for other backbones/layers/domains — plus `receiver_text17`, `receiver_mixed17`, `receiver_mixed41`).
- **No conversation logs, base-model weights, or third-party benchmark corpora** (e.g., WikiTableQuestions or ARC text) are redistributed.
- [MIT](LICENSE) covers original code and documentation; referenced external models and datasets retain their own licenses.
