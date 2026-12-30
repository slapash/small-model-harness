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
