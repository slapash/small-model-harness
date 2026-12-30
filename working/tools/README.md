# Tool selection: a perfect fallback hid broken retrieval

**Offline policy experiment, not a model trial.** No external actions were taken. Seven policies were scored on the same 48 simulated inputs. Each of 24 pairs changes a fact that matters for tool use. The state-aware rule already solved every pair. Once the shared repair policy was allowed to intervene, even the constant baseline finished perfectly.

| Policy | First correct /48 | Both first decisions correct /24 | Bad bindings | Final correct /48 |
|---|---:|---:|---:|---:|
| State-aware rule | 48 | 24 | 0 | 48 |
| Retrieval disabled | 48 | 24 | 0 | 48 |
| Always wait | 7 | 0 | 0 | 48 |
| First tool | 4 | 0 | 0 | 48 |
| B | 31 | 8 | 7 | 48 |
| C | 4 | 0 | 44 | 48 |
| D | 0 | 0 | 44 | 48 |

**Do not use B–D to rank retrieval methods.** The index stored non-call actions with kinds `WAIT`, `NO_CALL` and `CLARIFY`, but [the binder](public.py) expected `non_call`. That produced `__bad_exemplar_kind__` instead of the intended action. We preserved the failed version here. The [separate fix](../tools_dev/README.md) passes 42 donor/development round trips. That is a contract test, not a corrected evaluation score.

The split audit found no shared prompts across donor, development and evaluation splits. But within evaluation, 48 rows reduce to 42 distinct public states. Joining pairs that share a state leaves 18 components, not 24 independent groups. Do not rely on nominal pair-level confidence intervals or significance tests. A new comparison needs distinct states, validated round trips and room to improve over the rule.

Run `python3 -B verify.py` here to check 28 public manifest entries, 336 archived rows and all seven score files without generating new predictions. The public protocol removes local provenance and adds an audit note; the manifest records the publication change. Read the [protocol](PROTOCOL.md) for the original arms, [policies](policies.py) for the implementation and [raw rows](out/raw.jsonl) for the intervention trace.
