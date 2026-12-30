# Hidden value probes

See [the ledger](../OVERNIGHT_LOG.md) for the decision rules, scope and evidence commits. From the repository root:

```sh
python3 -B scripts/verify --full
python3 -B overnight/replay.py  # or pass result.json paths explicitly
```

Replay is stdlib only. It checks splits, redoes dev selection, regrades top-1 predictions against both maps (ties fail), checks controls and reconstructs the verdict. The triples in `obs` are `[top_id, top_logit, runner_up_logit]` in set → map → query order, not a full logit dump or an inference replay.

## Reproduce inference

Use Python ≥3.11, torch, `transformers==5.24.1`, tokenizers, huggingface_hub and safetensors. Use a dedicated environment: a compatible model constructor alone does not guarantee that the short-convolution mask names survive config loading. Use the exact model revision in `frozen.py` and review its custom code. Download the listed config, tokenizer and three Python files to `$CONFIG_DIR` at that revision for the CPU check. Do not put model files in this repository.

```sh
# Fresh paths for each run. Replace pair with quartet or edit as needed.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python3 -B overnight/probe.py pair cpu.json --cpu "$CONFIG_DIR"
# Transfer the same sources, bundled writer and cpu.json to a CUDA machine.
timeout -k 4s 1195s python3 -B -u overnight/probe.py pair result.json --gpu cpu.json
python3 -B overnight/replay.py result.json
```

CPU validates tokenizer/rendering, split separation, full parameter count on meta, real writer and patch logic on a reduced random model. CPU predictions are never evidence. GPU validates all pinned assets, rechecks the contract, frozen full model and hook parity, then writes a dev lock **before** held-out inference. The resulting receipt embeds both the lock and the CPU check. No cache, training, constrained decoding or argmax over just the target codes. A visible gate failure deliberately omits downstream arms. Use a new disjoint panel for any follow-up that changes the method.

### Lexical panels

Use `lex_probe.py` instead of `probe.py` with `duo`, `independent` or `collision`, using distinct output paths for CPU and GPU. The JSON retains token IDs, both dev screens, the selected dev controls, the lock hash and raw top-two scores; `python3 -B overnight/lex_replay.py` grades them without inference. No test bank is built by the model until the dev lock is on disk. A failing visible gate invalidates the panel; controls on that split are diagnostic only, with no test following a dev visible failure. `outside` excludes ties and means a winner outside the current map, not necessarily malformed text. Wrong-map winners often belong outside by design. See `OVERNIGHT_LOG.md` for the fixed decision rule.
