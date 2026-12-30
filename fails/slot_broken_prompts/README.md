# Failure: Unvalidated Prompts & Zero-Shot Block Recycling in `slot_trace`

**What failed:** While the primary `lookup` experiment in `slot_trace` produced a genuine breakthrough ([`working/slot_circuit`](../../working/slot_circuit/README.md)), two companion experiments bundled into the same 1-hour Colab run failed their **visible-text baselines** because no 5-second preflight prompt check was run first:

1. **Frozen `check` (Y/N verification):**
   - Visible text on frozen `LFM3-1.7B` scored only **`13/64` pairs** (defaulting to `'N'` on 179/256 rows), far below the protocol's own `48/64` validity gate. *(Note: `text17` and `mixed17` passed the visible gate at `59/64` and succeeded at `56–60/64` via native slot transplant; those valid arms live in `working/slot_circuit/`.)*
2. **Integrated 2-hop `loop` (`direct`, `visible`, `repeat`):**
   - Visible 2-hop text scored **`0/128` native pairs** (`246/256` emitted illegal non-X/Y token ID `2083`; even forced `X` vs `Y` was `2/128` pairs = pure chance).
   - `direct` (`0/128`, `236/256` illegal) and `repeat` (`0/128`, `253/256` illegal) are therefore uninterpretable.
   - **Architectural bug in `repeat`:** Pasting `blocks[14]` output directly back into `blocks[10]` on a **frozen, untrained hybrid conv+attention backbone** corrupts the residual stream (`0/256` legal tokens).
3. **Staged 2nd hop (`stage2` / `oracle` / `soft` / `hard`):**
   - A newline hack (`What letter corresponds to\n{key}?`) was inserted to strip the leading space before `A`/`B`.
   - Even the **visible gold `oracle`** got **`64/64`** on `A: X / B: Y` (`second == 0`) and **`0/64`** on `A: Y / B: X` (`second == 1`), predicting `'X'` on all 128 reversed rows!

## Lesson for future work

- **Always run a 5-second visible-prompt gate (`≥90%` on every mapping and row order)** before launching multi-arm causal sweeps or looping experiments. *(Follow-up update: [`working/native_slot_writer`](../../working/native_slot_writer/README.md) subsequently repaired visible `check-2` to **64/64** and visible `stage2-16` to **8/8**, while 8/8 tested `direct` 2-hop phrasings remained failing.)*
- Never evaluate zero-shot layer recycling on an untrained hybrid conv+attention backbone; recurrence must be trained against an iso-parameter non-looped baseline.

## Replay offline

```sh
python3 -B fails/slot_broken_prompts/replay.py
```
