# LFM3-B3-M-1229 Protocol (Frozen Before Evaluation)

> **Publication note:** Host paths and endpoint removed. The original plan overstates numeric separation: donors and tasks share some numerals. The live runner is omitted; its digest is historical only. See [recount](README.md).

- **Experiment ID:** `LFM3-B3-M-1229`
- **Question:** Can verified in-context examples that show how to correct intermediate mistakes (`Arm C`) replace a blind second-turn review (`Arm E`, conditioned on `Arm A`) on NEW multistep everyday math problems for frozen `LFM3-1.7B-QAD-Q4_0.gguf`?
- **Model:** `LFM3-1.7B-QAD-Q4_0.gguf`
  - **SHA-256:** `43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452`
- **Inference Server:** `llama-server` (local)
  - **Flags:** `-ngl 99 -np 1 -c 8192 -t 4 --no-webui --jinja --reasoning off -fa on --alias b3-math`
  - **Bounded Lifetime:** `timeout 1800` (30 minutes hard cap), single serial slot (`-np 1`), recorded PID stopped explicitly on exit.
  - **Decoding:** Greedy (`temperature=0.0`, `top_k=1`, `top_p=1.0`, `seed=42`, `max_tokens=160`, `cache_prompt=False`), no tools, no grammar, no reference answers.

## 1. Frozen Dataset & Split Design

- **Donors (4 examples, strictly disjoint from all evaluation scenarios and numbers):**
  - 3 families represented in donors (`unit_packs`, `capacity_reserve`, `running_order`) plus 1 clean donor.
  - **Arm A (Zero-shot):** No examples.
  - **Arm B (Clean examples):** 4 clean worked examples ending in `FINAL: <integer>`.
  - **Arm C (Verified error-correction examples):** Donors 1–3 show a realistic intermediate mistake, a brief explanation of the error, and the verified correction; donor 4 remains clean.
  - **Arm D (Shuffled / incompatible repair control):** Same 4 donor problems, but the repair explanations/corrections for donors 1–3 are cyclically permuted `[1, 2, 0, 3]` so each repair is mismatched to its problem; donor 4 unchanged.
  - **Arm E (Blind second-turn review):** Given the original question and Arm A's raw response, asks the model with a neutral prompt to double-check its work and output the final answer (`FINAL: <integer>`). Cost of Arm E is measured as `Arm A + Arm E` (both latency and tokens).
- **Prompt Length Matching:** Prefix + sample question token counts for `B`, `C`, and `D` must be within **10%** via `/tokenize` BEFORE any generation starts (character lengths: `B=1390`, `C=1411`, `D=1411`).
- **Evaluation Set (12 paired groups = 24 questions):**
  - Each group has 2 parallel worlds (`world_a` and `world_b`) with distinct entities/numbers and different exact integer answers (primary metric: **both-world group pass rate out of 12**).
  - **Families:**
    - `unit_packs` (4 pairs = 8 questions) — seen family
    - `capacity_reserve` (4 pairs = 8 questions) — seen family
    - `running_order` (2 pairs = 4 questions) — seen family
    - `heldout_comp_total_pack` (2 pairs = 4 questions) — **held-out novel composition** absent from donors (combines running order / reserve with pack sizing)
- **Disjoint Smoke Set:** 3 tiny arithmetic questions (`<= 5` cap), disjoint from donors and evaluation set, logged in `raw.jsonl` with `is_smoke=true` and excluded from measured scores.
- **Cheap Baselines (Verified Locally):**
  - `cheap_text_number_rule`: `10/24` rows, `0/12` both-world pairs.
  - Majority answer baseline: `4/24` rows, `0/12` both-world pairs.

## 2. Strict Output Contract & Offline Scoring

- Model may show work, but must end with **exactly one final line**: `FINAL: <integer>`.
- **Rejections:** Cutoffs (`finish_reason != "stop"`), missing `FINAL:` line, multiple `FINAL:` lines, non-integer value, or trailing prose after `FINAL: <integer>`.
- **Categories Separated:** `VALID` (exact syntax match), `ABSTENTION` (explicit refusal / cannot determine), `INVALID` (syntax violation, truncation, or unparseable).
- **Primary & Secondary Metrics (`score.py`):**
  - Primary: Both-world group pass rate (`/12`), paired wins/losses/ties across arms, exact two-sided sign test `p`-value, and 10,000-resample bootstrap 95% CI on paired differences.
  - Secondary: Individual row accuracy (`/24`), syntax validity vs. accuracy, family breakdowns (including held-out composition), conversions (`A wrong -> E right -> C right` and `all A wrong -> E right`), regressions (`A right -> C wrong`), latency and tokens per correct answer (summing `A + E` for `E`).
- **Budget:** Exactly `3` smoke calls + `120` measured calls (`24 × 5`). No retries, no sweeps, no expansions after opening results.
- **Incomplete Input Policy:** `score.py` hard-fails on missing or duplicate `(arm, case_id)` records.

## 3. Promising-Result Gate (Frozen)

Arm `C` is judged **PROMISING** if and only if ALL of the following hold on the 12 both-world groups (and conversion check):
1. `C` achieves net `>= +2` both-world groups over `A` (`C - A >= 2`).
2. `C` achieves net `>= +2` both-world groups over `B` (`C - B >= 2`).
3. `C > D` on both-world groups.
4. `C >= E` on both-world groups.
5. `>= 1` conversion (`A wrong -> E right -> C right` on individual rows).

## 4. Frozen File SHA-256 Hashes (Pre-Evaluation)

| File | SHA-256 |
| --- | --- |
| `dataset.py` | `c0559c1d7f6599de493b9ca48a3dff2079e390fa79ae93a8bca4f078a0eeeb28` |
| `score.py` | `0ae620158673f06894b5faf2db1bea51619f18693330c21906c4c20b4dadae24` |
| `run_b3.py` | `c9ed9d7cced12e838c86e163f70063504d8ee7271dcc87361ec8ea9f2ba17533` |
| `tests/test_b3_math.py` | `4926dadcc3a93f991cb105f44b50ed213d9179db622baa7b012550c2a044bc3f` |
| `questions.json` | `a0bf93711803a937a96377683757f54d26abad4c742082f16a32a7300b9299fc` |
| `keys.json` | `57bcb115d32e7821e80c9cbb25fb1bdfd9bef1b0d07644d8d806d24a9fe3e3ef` |
| `donors.json` | `955b38bc5d8e531a4805c780801d4270f178d932f3c539aeb237a47a61579301` |
| `smoke.json` | `97857370fa2e93a4fe593568cfbb971e8a11b7225cefe46ccbc165a973be9914` |
