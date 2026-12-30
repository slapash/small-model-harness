# R2 · Prepare a machine-readable artifact manifest via Hermes

R1 is stopped on **development**, not a pass. The literal total alone did not
make the quota decision reliable. Spelling out the leading-digit rule got both
dev visible cases and the higher-cap case right, but the internal arm still
said SPLIT at 37,901,076 / 40,000,000. The wrong donor changed the number
but not the decision; the stock run hit 256 tokens, which is not an arithmetic
loss. No repository inference or release action occurred in R1. Earlier trial
summaries are in development.json. The same backbone and sum module now face a
separate operational question: can the agent inventory a bundle correctly?

## Freeze before the first repository turn

- Keep R1's fixed CPU snapshot, guards, isolated Hermes tool and matched
  inputs. The tool reports individual names and byte lengths, never the count
  or sum. A dedicated single-purpose request: return **one line of JSON** with
  exactly two integer fields `files`, `bytes` for concatenation without padding.
  The cartridge receives numeric operands only and writes only the total;
  the file count and JSON are the model's job. No grammar, forced tokens,
  response repair, result substitution, or calculator tool. Greedy 1024-token
  ceiling per completion, two generations, one listing. A timeout, length
  finish, malformed answer or tool failure cannot establish a stock numeric miss.
- Development only: the disjoint R1 sparse files. We probed alternative header,
  single-field and two-field formats on recorded dev tool histories. Require
  visible to pass on full and reduced, and check all controls on full before
  running the real task. Retain every trial; no reuse of test items for tuning.
- Primary: actual `internals/weights/*.safetensors` from 7e9309e. Independent
  reference: Git blob sizes / on-disk logical bytes. Success requires stock to
  emit a parseable manifest with an incorrect byte count, and sum, visible
  and native to get both integers exactly right. Blank must not solve it;
  wrong donor must give the reduced byte total while keeping the **real count**.
  Hidden recipients must match and all requests must match across arms. Check
  visible first. No evidence of superiority over a plain-text total on a tie.
- Predeclared countercheck: same request, exclude the largest file. Report
  all six arms separately, including any count errors. A repeat success on this
  closely related subset is not a second independent task. Never tune on it.
  Do not expose the active Hermes profile, upload anything or train weights.
