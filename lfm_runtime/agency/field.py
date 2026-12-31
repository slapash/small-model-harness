"""Frozen local tool-decision study. Only data in the private cache, never tool execution."""

import hashlib
import json
import re
from pathlib import Path
from time import monotonic

from . import bench
from .router import propose

BASE = bench.URLS["simple"].split("BFCL_v4")[0]
EXTRA = {
    "multiple": (
        BASE + "BFCL_v4_multiple.json",
        "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    ),
    "multiple-answers": (
        BASE + "possible_answer/BFCL_v4_multiple.json",
        "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    ),
}
ARMS = ("stock", "rules", "agent")
LIMIT = 256


def digest(o):
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def data(k, extra=EXTRA):
    if k in bench.DIGESTS:
        return bench.content(k)
    b = (bench.ROOT / k).read_bytes()
    if hashlib.sha256(b).hexdigest() != extra[k][1]:
        raise ValueError(k)
    return b.decode()


def lines(k):
    return [json.loads(x) for x in data(k).splitlines() if x.strip()]


def key(g):
    return re.sub(r"[^\w]", "", g.casefold())


def witness(t):
    if t is None:
        return None
    ((name, values),) = t.items()
    return name, {k: v[0] for k, v in values.items()}


def order(i):
    return hashlib.sha256(("field-1:" + str(i)).encode()).hexdigest()


def panel():
    seen = {key(x[2]) for x in [*bench.examples(), *bench.dev()]}
    out = []
    for k, a in [
        ("multiple", "multiple-answers"),
        ("simple", "answers"),
        ("irrelevant", None),
    ]:
        truths = {r["id"]: r["ground_truth"] for r in lines(a)} if a else {}
        start = len(out)
        for r in sorted(lines(k), key=lambda r: order(r["id"])):
            i = r["id"]
            [[msg]] = r["question"]
            g = msg["content"]
            if key(g) in seen:
                continue
            seen.add(key(g))
            fs = bench.schema(r["function"])
            [t] = truths[i] if a else [None]
            assert g and fs and (len(fs) > 1) == (k == "multiple")
            assert t is None or set(t) <= {f["name"] for f in fs}
            assert bench.meets(k, t, witness(t)) and not bench.meets(k, t, False)
            assert not bench.meets(k, t, ("__bad__", {}))
            out.append((k, i, g, fs, t))
            if len(out) - start == 100:
                break
        assert len(out) - start == 100
    assert len({x[1] for x in out}) == 300
    return sorted(out, key=lambda row: order("mix:" + row[1]))


PANEL = "233b768178f4f53887ad81bf2c462bbc905187e09de0f41b44c4938f2af17a31"


def result(case, r):
    if not r["trace"].get("eos", True):
        return False
    return bench.native(r["text"], case[3]) if r["arm"] == "stock" else r["call"]


def grade(case, r):
    k, _, _, _, t = case
    got = result(case, r)
    return {
        "ok": bench.meets(k, t, got),
        "invalid": got is False,
        "cap": not r["trace"].get("eos", True),
        "withheld": got is None,
        "attempt": bool(got)
        or (
            r["arm"] == "stock" and bool(re.search(r"<tool_call|<function=", r["text"]))
        ),
        "name": bool(got and t and got[0] in t),
    }


class Meter:
    def __init__(self, engine, audit):
        self.e = engine
        self.audit = audit
        self.text = ""
        self.trace = {}

    def __getattr__(self, k):
        return getattr(self.e, k)

    def generate(self, messages, tools, arm, limit):
        assert not self.trace and limit == 64
        self.text, self.trace = self.e.generate(
            messages, tools, arm, LIMIT - self.audit.get("completion", 0)
        )
        return self.text, self.trace


def predict(engine, arm, g, fs):
    assert arm in ARMS
    tic = monotonic()
    audit = {}
    call = None
    if arm == "stock":
        text, trace = engine.generate(
            [{"role": "user", "content": g}],
            [{"type": "function", "function": f} for f in fs],
            "stock",
            LIMIT,
        )
        audit = trace
    else:
        meter = Meter(engine, audit)
        pair = propose(meter if arm == "agent" else None, g, fs, audit)
        if pair:
            call = [pair[0]["name"], pair[1]]
        text, trace = meter.text, meter.trace
    elapsed = monotonic() - tic
    assert audit.get("completion", 0) <= LIMIT
    return {
        "arm": arm,
        "call": call,
        "text": text,
        "trace": trace,
        "selected": audit.get("selected"),
        "prompt": audit.get("prompt", 0),
        "completion": audit.get("completion", 0),
        "seconds": elapsed,
    }


def load(gpu=False):
    from ..engine import REVISION, DecimalPort, Engine

    e = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    if gpu:
        import torch

        e.model.to("cuda")
        e.identity.update(
            device=str(e.model.device),
            gpu=torch.cuda.get_device_name(),
            cpu_gate=e.identity["preflight"],
        )
        with torch.inference_mode(), torch.device("cuda"):
            e.reader = DecimalPort(e.tok, e.embed)
            e.identity["preflight"] = e.preflight()
    print("MODEL", e.identity, flush=True)
    return e


def smoke(e):
    cases = list(bench.dev())
    cases.append(("simple", 6, cases[0][2], [cases[0][3][0]], cases[0][-1]))
    out = []
    for case in cases:
        trials = [predict(e, a, case[2], case[3]) for a in ARMS]
        out.append({"id": case[1], "runs": trials})
        print(
            "dev",
            case[1],
            [
                (
                    r["arm"],
                    grade(case, r)["ok"],
                    r["completion"],
                    round(r["seconds"], 3),
                )
                for r in trials
            ],
            flush=True,
        )
    assert any(
        grade(c, r["runs"][0])["ok"] for c, r in zip(cases[:4], out[:4], strict=True)
    )
    assert all(grade(c, out[0]["runs"][j])["ok"] for j in [1, 2] for c in [cases[0]])
    return out


if __name__ == "__main__":
    assert digest(panel()) == PANEL
    e = load()
    with (bench.ROOT / "field-laptop.json").open("x") as fp:
        json.dump({"identity": e.identity, "rows": smoke(e)}, fp)
