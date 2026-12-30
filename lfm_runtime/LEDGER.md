# R4–R6 · Count, total and a budget decision in isolated Hermes

## What is being tested

Can the frozen 1.7B model use a **count** in addition to a total and act on a
**comparison** without being given the action? R4 reuses two failures, not new
test data. R5 is development. The R6 design, cases and scorer below are fixed
before inference on those cases. Historical [R1](PROTOCOL.md), [R2](MANIFEST.md)
and [R3](TRANSFER.md) criteria and failures still stand.

The same installed Hermes Agent gets a fixed system prompt, one read-only tool
and a disposable home. Two model completions per trial: request the listing,
then answer. Inputs are real immediate filenames and logical byte sizes (a
sparse fixture for R5), not file contents. No side effects of SHIP or SPLIT.
Frozen `f72dfe953f534820b0cbbbff63b003fd2d43ced5`, BF16 CPU SDPA, six threads,
greedy, thinking disabled, cache reset each request, zero trainable parameters.
Launch preflight checks zero/identity/removal parity and a positive intervention.

### Treatment and controls

`lfm3-ledger` selects a single specialist explicitly. The host identifies rows
and an optional unique `Byte cap:` header. The port recognizes digit chunks
from their embeddings. Ordinary exact code counts rows, sums bytes and compares
with the cap. It has no access to the action policy. In a separate short context
(BOS + seven preceding tokens + labelled values) the frozen first block produces
donor vectors. These replace only the count, total and optional relation value
slots at block 0 during recipient prefill. Labels and slot widths are visible;
value tokens are blanks. The original listing, cap and policy are still present.
The hook comes off before greedy decoding. The model must produce the JSON.
This is not learned arithmetic, routing, a token-free interface or proof that
hidden delivery is necessary.

- `ledger-visible`: literal values in the same frame. Gate **each case** here.
  Keep any failure, do not run the other arms on that case, report as blocked.
- `ledger-native`: donor from the entire literal context instead of the short one.
- `ledger-blank`: same blank recipient as ledger with an identity hook and no write.
- `ledger-wrong`: swap just one vector. On manifests, decrement count by one;
  on quota cases, swap above to below and below/equal to above. Other vectors
  come from the unchanged donor, not the states downstream of the changed token.
- `sum`: previous local total-only intervention. `stock`: unmodified model input.
  Requests, tool outputs, model settings and decoding limits are paired across arms.

### Rules fixed for transfer

One JSON line, exact fields, integer numbers (not booleans), no extra prose,
duplicate keys, arithmetic expressions or repairs. The raw completion and Hermes
answer must agree for credit. Compare to `len`, `sum` and the stated inequality
independently, not to cartridge output. Report wrong fields separately from bad
syntax. A repeated tool call instead of an answer fails: a third request hits
the two-completion budget. Only the recorded identical second tool call and
specific budget refusal are accepted as evidence of that failure. Unrelated
transport errors stop the run. Invalid raw text stays invalid even if Hermes
strips a closing thinking tag. Prior records are never regenerated in place.

A usable win is an exact ledger answer where stock fails. A reversal requires
an exact ledger answer and **only** the expected field changed under the swap.
Controlled credit also requires exact native and a non-exact, **completed** blank
run; a repeat/refusal cannot earn this credit. A strict numeric win additionally
requires a **parseable wrong byte value** from stock. Ties with literal facts do
not demonstrate an advantage over text. The gate makes this a transfer check on
literal-solvable cases, not an unbiased estimate of hidden vs literal accuracy.
Report all six planned cases and the number actually paired. No optimization or
second attempt based on held results.

## Development and regression cases

R4 reuses post and tail with the same request and raw input token hashes as R3.
R5 changes R1’s output contract to a three-field JSON object and explicitly
maps below/equal/above to actions. It is **not** a rerun of the original prompt.
The equality pair discloses the total in the cap and tests policy only.

| Case | Literal / ledger / native | Swapped vector | Blank | Sum only | Stock |
|---|---|---|---|---|---|
| post | 6 / 597,368 | 5, total unchanged | count + bytes wrong | count wrong | invalid |
| tail | 9 / 7,580,928 | 8, total unchanged | invalid | count wrong | invalid |
| under | 7 / 37,901,076 / SHIP | SPLIT | repeat | invalid | repeat |
| over | 8 / 51,421,609 / SPLIT | SHIP | repeat | invalid | invalid |
| equal | 8 / 51,421,609 / SHIP | SPLIT | repeat | invalid | repeat |
| strict equality | literal invalid; STOP | — | — | — | — |

Both count regressions passed all controls. Three relation swaps reversed the
choice without changing either number, but all three blanks called the tool
again instead of producing a completed answer, so **no full control credit**
for those dev quota outcomes. No valid wrong stock total was beaten here.
Strict equality produced prose and a stray closing think tag even with thinking
disabled. Raw and displayed responses were both invalid; the visible gate stopped
that branch before any latent run. We did not retry or change policy wording.

## R6 · Held inventories

[Inventory](held_ledger.json) checked against Git `f50165e` and the local files.
No filename, individual size or total overlaps R4/R5. The metadata and reference
answers were examined **before** inference. Five new directories, six tasks;
the two one-byte comparisons are paired, not independent replications. The
inclusive policy is used on all four quota cases. Strict equality is not promoted.

| Directory | Suffix | Files | Bytes | Cap → expected action |
|---|---|---:|---:|---|
| `fails/arithmetic` | .json | 6 | 21,092 | 25,000 → SHIP |
| `working/harness` | .json | 3 | 33,189 | 25,000 → SPLIT |
| `working/tools` | .py | 9 | 136,929 | 136,928 → SPLIT; 136,930 → SHIP |
| `working/tools/data` | .jsonl | 9 | 281,715 | manifest only |
| `working/tools/out` | .json | 7 | 605,007 | manifest only |

Both one-byte decisions must be right to call the boundary pair solved. A
reversal on just one does not establish reliable use of comparison information.

## R6 held-out results · design frozen at `ff0edb7`

All six planned cases passed the visible gate and were paired across all seven
conditions. The ledger fixed both count errors made by the sum-only version on
new directories. **Supplying the same facts in text worked just as well.**

| Case | Ledger, text and native | Sum only | Stock | Effect of swapping one fact |
|---|---|---|---|---|
| Arithmetic | Exact | 5 files instead of 6 | Repeated tool | Action reversed |
| Harness | Exact | Exact | Repeated tool | No change |
| Tools, cap 136,928 | Exact, SPLIT | Exact | Repeated tool | Action reversed |
| Tools, cap 136,930 | Exact, SHIP | Exact | Repeated tool | Action reversed |
| Data | Exact | 8 files instead of 9 | Invalid output | Count changed only |
| Logs | Exact | Exact | Wrong count and total | Count changed only |

- **Usable outputs:** ledger 6/6, text 6/6, native 6/6, sum 4/6, stock 0/6.
  Sum already got all four actions right. Changing the comparison alone reversed
  3/4 actions, including both one-byte cases; it did not reverse the harness case.
  This is evidence of use on some inputs, not a demonstrated gain in decisions
  over sum alone. Five inventories and a single prompt family limit generalization.
- **Controls:** the blank condition repeated the tool on all four quota cases.
  It completed both manifests with invalid output. Thus only the two manifests
  satisfy the full control rule, despite five successful reversals in six cases.
  Strict equality remains unsupported after the R5 stop.
- **One strict numeric win:** on logs stock emitted valid JSON with 6 files and
  655,828 bytes instead of 7 files and 605,007 bytes. The old sum and the text
  control also succeeded. The swap tested the count, not the total: it cannot
  establish that this new mechanism was necessary for the byte correction.
- **Median trial seconds** (six per condition): ledger 8.13, literal 8.25,
  native 8.00, swapped 8.17, blank 7.55, sum 7.41, stock 6.70. Not a speed
  comparison: completion lengths and failure modes differed. The client hit its
  wall-time limit after 40 records; only the two missing stock records were
  resumed. The original 40 checksums matched after completion.

In a separate smoke test with evaluation disabled, `/v1/models` listed only
stock, sum and ledger, and `/trial` returned 404. Two isolated Hermes calls on
`working/tools` returned 9 files and 136,929 bytes, SPLIT at 136,928 and SHIP
at 136,930, with one listing each. These repeats are not additional test cases.
No live profile, release action or model weight changes.

### Reproduce

Replay the archived grades: `python3 -B -m lfm_runtime.ledger_replay`.
For fresh inference from the repository root, follow the runtime README setup
and start `./lfm_runtime/serve.sh --evaluate` in another terminal. Use a fresh
output directory. If interrupted, restart the bounded server as needed and rerun
only the Python command with the same directory. Existing records are read,
not overwritten.

```sh
out=$(mktemp -d)
python3 -B -m lfm_runtime.study --out "$out" r6-arith-25000 r6-harness-25000 r6-tools-136928 r6-tools-136930 r6-data r6-logs
```
