# Frozen LFM3 in Hermes: artifact manifests

For the opt-in `lfm3-agent` endpoint, see [tool routing, permission tests and isolated Hermes results](agency/README.md). It is not the default.

The `lfm3-sum` model returned `{"files": 8, "bytes": 57668888}` for the actual
`internals/weights` directory. `lfm3-stock` copied the operands with `+` signs
instead of returning an integer. The former is usable by a JSON consumer and
the latter is not. **The stricter experiment failed:** stock did not return a
parseable but numerically wrong total. Plain-text delivery of the same sum tied
the hidden write. This is a narrow system result, not a general arithmetic gain.

## Run it

From the repository root, on the prepared Linux machine, start the CPU runtime:

```sh
./lfm_runtime/serve.sh
```

After the server is ready, use a second terminal with the installed Hermes Agent
Python environment (`python3 -I -c 'import run_agent'` must work):

```sh
python3 -I -B lfm_runtime/audit.py internals/weights --arm sum
python3 -I -B lfm_runtime/audit.py internals/weights --arm stock
python3 -I -B lfm_runtime/audit.py working/tools --suffix .py --arm ledger --cap 136928
python3 -I -B lfm_runtime/audit.py working/tools --suffix .py --arm ledger --cap 136930
```

Use the environment's actual `venv/bin/python3`, not a bootstrap launcher that
tries to install Hermes again under a temporary HOME. The client uses a disposable
HOME and HERMES_HOME, a fixed task prompt and loopback-only Python networking.
It does not configure your daily assistant. Give it a different directory to audit
other bundles. It reads names and logical byte sizes of immediate regular,
non-symlink `.safetensors` files by default; `--suffix` also accepts `.py`, `.json`
and `.jsonl`. Nothing is concatenated or released.

`lfm3-ledger` adds measured count and total. With `--cap` it also supplies the
relation to the byte limit, not an action. The model is asked to return `SHIP` if
the total is at most the cap, `SPLIT` otherwise. The `--strict` variant is
experimental: its equality case failed even with literal facts. See
[results and controls](LEDGER.md). Treat these as suggestions; a completed
Hermes turn alone does not guarantee a valid or correct answer.

The loopback endpoint is `http://127.0.0.1:18743/v1` (`/models` and
`/chat/completions`; health at `/health` outside v1). This is a narrow Chat
Completions implementation: serial greedy generation, buffered streaming and
one supported tool contract, not a drop-in replacement for an entire desktop
profile. The launcher uses a user systemd scope with a 4352 MiB limit, no swap,
six CPU threads and a 590-second timeout. Stop earlier with Ctrl-C.

**Dependencies on another host.** Set `LFM_CACHE` (default `~/.cache/lfm3-audit`)
with a Python 3.12 environment at `env/` and a trusted, local copy of
`LiquidAI/LFM3-1.7B` at `f72dfe953f534820b0cbbbff63b003fd2d43ced5/`
under that cache. Match the ten files listed in [snapshot.sha256](snapshot.sha256),
including the pinned model code. The tested server used `torch==2.16.0+cpu`
(PyTorch CPU wheel index) and `transformers==5.24.1`. No base weights are
included. The server runs offline and verifies the snapshot before loading it.
The Hermes client is a separate process and does not need PyTorch.

## What did the work in the original sum experiment?

1. [audit.py](audit.py) runs the installed `run_agent.AIAgent` with a fixed
   system prompt. LFM3 generates the call to `list_artifacts`. Hermes executes
   the registered read-only tool and sends its listing back to the server.
   The tool does not supply either answer field.
2. The model ID explicitly selects stock or **one** cartridge. For the latter,
   the server locates size spans structurally. [The read port](engine.py)
   identifies decimal chunks from the prefix embeddings; [IntegerSum](cartridge.py) adds the
   integers. The specialist does not return a count, decision or JSON response.
3. [The engine](engine.py) tokenizes the total for a short, separate donor pass
   (BOS, seven context tokens, digits). It writes the donor's block-0 output
   into placeholder positions in the recipient prefill and removes the hook.
   The recipient sees a total label and blanks, not the literal digits. Slot
   width can convey length. This is not token-free encoding or learned routing.
4. Frozen LFM3 generates the answer from its cache, including the count and
   JSON syntax. No forced JSON, expression evaluation or output repair. The
   same BF16 SDPA weights serve both IDs (1,728,801,536 parameters, zero
   trainable). Startup checks include BOS and hook parity.

## Evidence and limits

[Protocol R1](PROTOCOL.md) stopped in development: even with the sum available,
the model could not reliably decide whether a bundle fit a quota. See the
[dev record](development.json). The distinct [manifest task R2](MANIFEST.md)
was frozen in `98fac2c` after disjoint development and before repository inference.
The reference is logical file length, independently checked against Git blob
sizes at `7e9309e`, not disk blocks. Both arms had the same external prompt,
tool, evidence and request budget. Each turn had a tool call and final response.

| Mode | Full: 8 files | Without largest: 7 files |
|---|---:|---:|
| Stock, no frame | invalid JSON | invalid JSON |
| Blank, no change to placeholder states | invalid JSON | 11,220,112 |
| Sum, short donor | 57,668,888 | 41,112,480 |
| Visible, literal sum | 57,668,888 | 41,112,480 |
| Native, full-context donor | 57,668,888 | 41,112,480 |
| Wrong, swap totals only | 41,112,480 | 57,668,888 |

The numbers in the table are returned bytes. All valid manifests above kept the
correct count, even with swapped totals. The subset excludes `e3r_writer.safetensors`
and is a countercheck, not an independent win. [Full stock](evidence/full-stock.json)
took 9.978 s and [full sum](evidence/full-sum.json) 7.219 s; these are individual
turns, not a speed benchmark. A fresh non-evaluation sum run also returned the
exact full manifest (7.497 s).

[Transfer R3](TRANSFER.md) fixed three further [inventories](transfer.json)
before inference. For `kv` (5 files, 3,604,920 bytes), stock and sum tied.
For `post` (6 files, 597,368 bytes) and `tail` (9 files, 7,580,928 bytes), the
visible control got bytes right but counted 7 and 8 files respectively. We
stopped on each, without running the other modes. Neither R2 nor R3 passed the
predeclared numeric-error criterion. A direct filesystem sum would be simpler
for this specific job. No LoRA, recurrent passes through the backbone or LastKV.

## Verify without inference

```sh
python3 -B -m lfm_runtime.replay
python3 -B -m lfm_runtime.ledger_replay
scripts/verify --full
```

Replay checks archived turns, reference values, matched requests and controls.
A zero exit means the evidence reproduces, **including negative results**.
To collect new traces, use `./lfm_runtime/serve.sh --evaluate` and add
`--record /path/to/new.json` to an audit call. Use a trusted private machine:
evaluation mode exposes trial controls on loopback and records raw prompts,
filenames, tool responses and model outputs. Do not overwrite archived trials.
