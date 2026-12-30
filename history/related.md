# Related work: source checks, not model replications

## HydraStream

Ulises Cardella (`@krexillo` on X, as credited in the license [3]) describes a removable AsyncTool cartridge on frozen Qwen2.5-1.5B-Instruct. The reported 3.31 MB component learns a protocol for spawning, waiting for and cancelling tools, including out-of-order replies. An observed concurrency count is not a wall-clock speedup. [1][2]

We reconstructed the prompt overlap from the generator rather than training a cartridge. With seed 42 and 256 training examples there were 53 distinct training prompt keys. All 24 evaluation rows at seed 999 matched training keys (18 distinct, all seen). The reported 24/24 therefore does not demonstrate transfer to new prompts. Seed 1001 produced 17 distinct out-of-distribution keys with no training matches; we did not establish a score for that split. Prompt overlap is not a claim that every full trajectory was identical. [1][2]

The linked bus and transfer experiments use small randomly initialized transformers. They are not evidence of transfer between pretrained local assistants. [4][5] We did not run GPU training or reproduce the other reported capabilities. HydraStream has its own Non-Commercial Research License [3]; no code, weights or data from it are included here.

## Riemann-8K

The authors report average pass@1 rising from 15.41% to 34.50% and pass@4 from 22.45% to 46.38% for Qwen3.8-27B after supervised training on verified Lean proofs. [6][7] These results do not measure the effect of adding examples at inference time to a 1.7B model, or count how many conversational turns a proof required. The [arithmetic pilot](../fails/arithmetic/README.md) tests a separate hypothesis using original tasks, not these proofs or a fine-tuned checkpoint.

## Sources

[1] https://github.com/krexito/hydrastream/blob/97cc844364b57583aea6d3700fee4ef57125cdd9/scripts/kaggle_async_tool_cartridge_qwen15b.py — HydraStream: AsyncTool reproduction and scorer
[2] https://github.com/krexito/hydrastream/blob/97cc844364b57583aea6d3700fee4ef57125cdd9/hydrastream/cartridges/async_tools.py — HydraStream: AsyncTool implementation
[3] https://github.com/krexito/hydrastream/blob/97cc844364b57583aea6d3700fee4ef57125cdd9/LICENSE — HydraStream: license
[4] https://github.com/krexito/hydrastream/blob/97cc844364b57583aea6d3700fee4ef57125cdd9/scripts/toy_universal_bus.py — HydraStream: universal bus toy demonstration
[5] https://github.com/krexito/hydrastream/blob/97cc844364b57583aea6d3700fee4ef57125cdd9/scripts/toy_weight_translator.py — HydraStream: weight translation toy demonstration
[6] https://huggingface.co/datasets/WaltonFuture/Riemann-8K-SFT — Riemann-8K-SFT: exercise formats and verification
[7] https://arxiv.org/pdf/2612.32252 — Wei et al.: Mining a Riemann Hypothesis Formalization for High-Quality Verified Training Data
