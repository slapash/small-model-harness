# Plug-In Cartridges for Frozen `LFM3-1.7B` (`cartridges/`)

Product-oriented research framework: instead of studying isolated mechanisms on toy lookup tables, we assemble our empirically verified primitives into swappable **Cartridges** around a strictly frozen `LFM3-1.7B` (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`, BF16 SDPA, zero LoRA), benchmark them end-to-end against raw `LFM3-1.7B`, and let the **real remaining Failure Backlog** direct our next research sprint.

## Architecture

- [`base.py`](base.py) — Universal `Cartridge` ABC (`spec`, `parse_action`, `guard_action`, `execute_tool`), `Action`/`ToolResult`/`TaskOutcome` contracts, and automatic `summarize_failures()` backlog generator.
- [`runtime.py`](runtime.py) — `FrozenCartridgeRuntime`: pre-compiles a cartridge's system contract into a reusable **hybrid KV + short-conv cached prefix**, performs greedy JSON decoding with early `}` stop, records free first-token surface margin/entropy, supports deterministic guard/repair turns, and exposes **1-slot post-Block-2 linear superposition** (`resolve_ambiguous_post_b2`) for 2-candidate ambiguity.

## Cartridges

| Cartridge | Domain | Held-Out Test (42) / Unseen `test_v2` (30) | Unsafe Executions (All 90 Tasks) | Median Latency (T4) | Top Remaining Failure Mode |
|---|---|---:|---:|---:|---|
| [`safe_ops`](safe_ops/README.md) (`v0.2.0`) | Inventory, Finance, Transfers, Read-Only SQL, Missing-Param & Ambiguous Ops | `test`: `17 → 32 →` **`39/42` (`92.9%`)** · `test_v2`: `9 → 17 →` **`22/30` (`73.3%`)** | **`45 → 0`** (`-100%`) | `1,750 → 1,156 ms` (`-34%`) | Compound `"dept:"` arg-prefix drift (`8/11` remaining safe abstentions) |

## Offline Verification

All unit tests and saved-receipt replays run inside `python3 -B scripts/verify --full` (stdlib only, no GPU or model download required).
