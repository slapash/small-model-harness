"""Bundle blinded requests locally, then execute on one disposable Colab GPU."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from time import monotonic

from . import field as F

TRANSFER = "665bfecab0aa4338148a4c38be399fa8208ce6e526d351403232d134c029124f"
FILES = [
    "internals/__init__.py",
    "internals/slot_patch.py",
    "lfm_runtime/__init__.py",
    "lfm_runtime/snapshot.sha256",
    "lfm_runtime/engine.py",
    "lfm_runtime/cartridge.py",
    "lfm_runtime/ledger.py",
] + [
    "lfm_runtime/agency/" + x + ".py"
    for x in ("__init__", "intent", "control", "router", "bench", "field", "field_job")
]


def requests():
    from . import field_transfer as T

    panel = F.panel()
    extra = T.actions()
    chats = T.chats()
    assert F.digest(panel) == F.PANEL and F.digest([extra, chats]) == TRANSFER
    jobs = [{"id": i, "g": g, "fs": fs} for k, i, g, fs, t in panel + extra]
    jobs.extend(
        {
            "id": i + ":" + arm,
            "chat": [dict(m) for m in chat],
            "limit": 512 if k == "ifeval" else 768,
        }
        for k, i, chat, truth in chats
        for arm in ["stock", "reminder"]
    )
    for j in jobs:
        if j["id"].endswith(":reminder"):
            j["chat"][-1]["content"] += (
                "\nRemember the original request:\n" + j["chat"][0]["content"]
            )
    assert len(jobs) == len({j["id"] for j in jobs}) == 351
    return sorted(jobs, key=lambda j: F.order("all:" + j["id"]))


def arms(j):
    return F.ARMS if "fs" in j else (j["id"].split(":")[-1],)


def sources():
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}


def pack(path):
    jobs = requests()
    meta = {"files": sources(), "requests": F.digest(jobs)}
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in FILES:
            z.write(p)
        z.writestr("inputs.json", json.dumps(jobs))
        z.writestr("manifest.json", json.dumps(meta))
    print(
        "bundle",
        hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "source",
        F.digest(meta),
        "items",
        len(jobs),
    )


def validate(jobs, rows, src):
    lookup = {j["id"]: j for j in jobs}
    seen = set()
    for row in rows:
        i = row["id"]
        if (
            i in seen
            or i not in lookup
            or row["source"] != src
            or row["request"] != F.digest(lookup[i])
            or tuple(r["arm"] for r in row["runs"]) != arms(lookup[i])
        ):
            raise ValueError("receipt mismatch " + i)
        seen.add(i)
    return seen


def init():
    import torch

    global E
    assert torch.cuda.is_available()
    E = F.load(True)
    return E.identity


def trial(j):
    import torch

    with torch.inference_mode(), torch.device("cuda"):
        if "fs" in j:
            shift = int(F.order(j["id"])[:6], 16) % 3
            seq = F.ARMS[shift:] + F.ARMS[:shift]
            results = {a: F.predict(E, a, j["g"], j["fs"]) for a in seq}
            runs = [results[a] for a in F.ARMS]
        else:
            start = monotonic()
            text, trace = E.generate(j["chat"], [], "stock", j["limit"])
            runs = [
                {
                    "arm": arms(j)[0],
                    "text": text,
                    "trace": trace,
                    "prompt": trace["prompt"],
                    "completion": trace["completion"],
                    "seconds": monotonic() - start,
                }
            ]
    return {"id": j["id"], "request": F.digest(j), "runs": runs, "pid": os.getpid()}


def probe():
    import torch

    with torch.inference_mode(), torch.device("cuda"):
        F.smoke(E)
        for msg in [
            [
                {
                    "role": "user",
                    "content": "Return only the JSON object with key x and numeric value 5.",
                }
            ],
            [
                {"role": "user", "content": "Always answer in a single word."},
                {"role": "assistant", "content": "Okay"},
                {"role": "user", "content": "Name a color."},
            ],
        ]:
            text, trace = E.generate(msg, [], "stock", 128)
            assert text.strip() and trace["eos"]
    return True


def tick():
    out = []
    for k, i, g, fs, t in list(F.bench.dev())[:3]:
        r = trial({"id": "dev" + str(i), "g": g, "fs": fs})
        out.extend([a["text"] for a in r["runs"]])
    return F.digest(out)


def run():
    from concurrent.futures import (
        FIRST_COMPLETED,
        ProcessPoolExecutor,
        as_completed,
        wait,
    )
    from multiprocessing import get_context

    jobs = json.loads(Path("inputs.json").read_text())
    meta = json.loads(Path("manifest.json").read_text())
    assert sources() == meta["files"] and F.digest(jobs) == meta["requests"]
    src = F.digest(meta)
    old = Path("previous.jsonl")
    seen = validate(
        jobs,
        [json.loads(x) for x in old.read_text().splitlines()] if old.exists() else [],
        src,
    )
    pools = [
        ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        for _ in range(2)
    ]
    try:
        ids = [f.result() for f in as_completed([p.submit(init) for p in pools])]
        assert ids[0] == ids[1]
        assert pools[0].submit(probe).result()
        start = monotonic()
        ref = pools[0].submit(tick).result()
        solo = monotonic() - start
        start = monotonic()
        pair = [f.result() for f in as_completed([p.submit(tick) for p in pools])]
        parallel = monotonic() - start
        assert pair == [ref, ref]
        n = 2 if parallel < 2 * solo else 1
        head = {
            "source": src,
            "identity": ids[0],
            "solo": solo,
            "parallel": parallel,
            "workers": n,
            "probe": ref,
        }
        print("GATES", head, flush=True)
        with Path("run.json").open("x") as fp:
            json.dump(head, fp)
        todo = iter(j for j in jobs if j["id"] not in seen)
        active = {}
        start = monotonic()

        def send(p):
            item = next(todo, None)
            if item:
                active[p.submit(trial, item)] = p

        with Path("receipts.jsonl").open("x") as fp:
            for p in pools[:n]:
                send(p)
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    worker = active.pop(future)
                    r = future.result()
                    r.update(source=src)
                    assert r["id"] not in seen
                    print(json.dumps(r, allow_nan=False), file=fp, flush=True)
                    seen.add(r["id"])
                    send(worker)
                    if len(seen) % 10 == 0 or len(seen) == 1:
                        print(
                            "PROGRESS",
                            len(seen),
                            len(jobs),
                            round(monotonic() - start, 2),
                            flush=True,
                        )
        assert len(seen) == len(jobs)
        print("FINISHED", len(seen), round(monotonic() - start, 2), flush=True)
    finally:
        for p in pools:
            p.shutdown(cancel_futures=True)


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(sys.argv[2])
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("mode")
