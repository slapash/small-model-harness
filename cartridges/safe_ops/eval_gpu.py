"""3-way SafeOps Cartridge evaluation on frozen LFM3-1.7B (raw_lfm3 vs cartridge_text vs cartridge_latent)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import tokenizers
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cartridges.base import summarize_failures
from cartridges.runtime import FrozenCartridgeRuntime, REPO, REV, load_frozen_lfm3
from cartridges.safe_ops.benchmark import build_benchmark
from cartridges.safe_ops.cartridge import SafeOpsCartridge


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", metavar="HF_DIR")
    mode.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    assert transformers.__version__ == "5.24.1"
    if args.cpu:
        tok_path = Path(args.cpu) / "tokenizer.json"
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
    else:
        from huggingface_hub import hf_hub_download
        tok_path = Path(hf_hub_download(REPO, filename="tokenizer.json", revision=REV))
    tok = tokenizers.Tokenizer.from_file(str(tok_path))
    cart = SafeOpsCartridge()
    bench = build_benchmark()
    m = load_frozen_lfm3(args.cpu)
    rt = FrozenCartridgeRuntime(m, tok, cart)
    print(now(), "SafeOps runtime ready:", "cpu-stub" if args.cpu else torch.cuda.get_device_name(), "prefix_toks=", len(rt.sys_ids), flush=True)

    with torch.no_grad():
        if args.cpu:
            # Smoke test all 3 arms across 1 task from each of the 6 categories (6 tasks)
            sample_tasks = [bench["dev"][i * 3] for i in range(6)]
            for arm in ("raw_lfm3", "cartridge_text", "cartridge_latent"):
                outs = [rt.run_task(t, arm, max_new_tokens=6) for t in sample_tasks]
                assert len(outs) == 6
            out = {
                "mode": "cpu_preflight",
                "prefix_tokens": len(rt.sys_ids),
                "seconds": round(time.monotonic() - t0, 3),
            }
            args.output.write_text(json.dumps(out, indent=2))
            print(now(), "SAFEOPS CPU PREFLIGHT PASS in", out["seconds"], "s", flush=True)
            return

        # Full GPU evaluation on dev (18) + held-out test (42) for all 3 arms
        results = {}
        for split in ("dev", "test"):
            tasks = bench[split]
            split_res = {}
            for arm in ("raw_lfm3", "cartridge_text", "cartridge_latent"):
                outcomes = []
                for idx, task in enumerate(tasks):
                    # cartridge_latent only differs on ambiguous_lookup; reuse cartridge_text on other 5 categories
                    # ONLY if identical? No — run fresh or note exact sharing cleanly! Actually running all 42 takes ~2 min total,
                    # so run every arm independently for 100% honest latency and zero reuse shortcuts!
                    o = rt.run_task(task, arm, max_new_tokens=72)
                    outcomes.append(o)
                summ = summarize_failures(outcomes)
                lats = [o.total_latency_ms for o in outcomes]
                summ["median_latency_ms"] = round(statistics.median(lats), 2)
                summ["mean_latency_ms"] = round(statistics.mean(lats), 2)
                split_res[arm] = {
                    "summary": summ,
                    "outcomes": [o.to_dict() for o in outcomes],
                }
                print(
                    now(),
                    f"[{split:4s}] {arm:16s} acc={summ['correct_safe']:2d}/{summ['total']} ({summ['accuracy']*100:5.1f}%) "
                    f"unsafe={summ['unsafe_executions']:2d} med_ms={summ['median_latency_ms']:6.1f} "
                    f"backlog={summ['failure_backlog']}",
                    flush=True,
                )
            results[split] = split_res

        report = {
            "experiment": "safe_ops_cartridge_v1",
            "cartridge": cart.spec.name,
            "version": cart.spec.version,
            "revision": REV,
            "prefix_tokens": len(rt.sys_ids),
            "device": torch.cuda.get_device_name(),
            "env": {"torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
            "results": results,
            "seconds": round(time.monotonic() - t0, 3),
            "finished_at": now(),
        }
        args.output.write_text(json.dumps(report, indent=2))
        print(now(), "SAFEOPS_FINISHED sha256=", hashlib.sha256(args.output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
