# Failure: E3R Open-Vocabulary Collapse & 2-Way Probe Illusion

**What failed:** Training receiver LoRAs (`receiver_mixed17`, `receiver_mixed41`) on top of the frozen `e3r_writer` KV bank succeeded on new pairings of its 8 training names (`26/32`, `30/32`), then **collapsed on unseen names** (`novel`: `3/48`, `2/48`; `fresh`: `6/64`, `4/64`).

**Methodological trap caught:** An intermediate trace (`channel_trace`) ran a zero-noise 2-candidate nearest-template matcher (`h - off`) at layer 23, saw `63–64/64` distinguishability, and mistakenly concluded *"the writer works; stop improving the writer."*

## Root causes (verified offline by `replay.py`)

1. **`e3r_writer` is a 12-word closed hash, not an open-vocabulary encoder.**
   - It is a small GRU (`2048 → 128`) trained on only **12 words** (`amber..maple`) to trigger `dependents(<name>)`.
   - Pairwise L2 distances in `writer.json` collapse **~3×** on the 16 `fresh` OOD names: mean **`494.28`** (min `128.78`) within the 12 trained names vs. mean **`168.18`** (min `13.59`) within the 16 fresh names.
   - **12 of 16 fresh names collapse nearest to `maple`.**
2. **A 2-way zero-noise template matcher only tests injectivity.**
   - Any deterministic non-colliding hash—even an untrained random projection—passes 2-candidate nearest-template matching when both candidate reference vectors are supplied.
   - Proof: when [`working/slot_circuit`](../../working/slot_circuit/README.md) decoded the exact same E3R bank among all **16** fresh names at block 2 (`dictionary`), accuracy collapsed to `32/128` (`9/64` pairs, `120/256` collapsing to `pencil`), whereas bypassing E3R with a native block-2 residual jumped frozen LFM3 from `0/64 → 60/64`.
3. **8-name receiver LoRA memorization + tokenization confound.**
   - Training a 5.6M-parameter rank-8 LoRA on only 8 names (`amber..hazel`) memorized 8 KV signatures in blocks 0–7 instead of learning an open-vocabulary decoder—failing even on `novel` (`ivory..maple`), which E3R had seen.
   - 7/8 training words were 2-token words, while `ivory`, `maple`, and 15/16 `fresh` words were 1-token words; both trained receivers showed a shared bias toward `ivory` (`45/48` trials).

## Lesson for future work

- Never validate an open-vocabulary latent writer with a 2-candidate template matcher; require **multi-way / open-vocab decoding** and downstream counterfactual pair accuracy on **held-out unseen vocabulary**.
- Retire `e3r_writer` for open-vocabulary tasks; train native-space writers targeting the block 0–2 argument slot ([`working/slot_circuit`](../../working/slot_circuit/README.md)) on hundreds/thousands of diverse tokens.

## Replay offline

```sh
python3 -B fails/e3r_open_vocab_collapse/replay.py
```
