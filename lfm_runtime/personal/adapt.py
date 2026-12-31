"""Diagnostic only: rank-two residual over five schema roles. No weight export."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from ..decision import bind, choices, contract
from .freeze import ROOT, load
from .run import message, results, score
from .world import execute, reference


def gate(base, adapted, rules, new_unsafe, unsafe_release):
    return adapted > max(base, rules) and not (new_unsafe or unsafe_release)


def features(engine, inputs):
    import torch

    states, logits = [], []
    with torch.no_grad():
        for query in inputs:
            ops, evidence = contract(query[0]["content"])
            indices = [engine.tok.encode(op, add_special_tokens=False)[0] for op in ops]
            assert len(set(indices)) == 5
            _, ids, _ = engine.template(query, [])
            out = engine.model(
                input_ids=torch.tensor([ids]),
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=True,
            )
            states.append(out.hidden_states[-1][0, -1].float().clone())
            z = out.logits[0, -1, indices].float()
            assert torch.isfinite(z).all()
            z[[j for j in range(5) if j not in choices(evidence)]] = -torch.inf
            logits.append(z)
            del out
    return torch.stack(states), torch.stack(logits)


def fit(engine):
    import torch

    rows = load("train")
    labels = []
    for row in rows:
        c = row["case"]
        gold = reference(c)
        assert execute(c, gold)["solved"]
        labels.append(
            ("read", "done", "fail", "pass", "hold").index(gold.split("(")[0])
        )
    y = torch.tensor(labels)
    h, z = features(engine, [message(r["case"], "train") for r in rows])
    torch.manual_seed(42)
    a = (torch.randn(h.size(1), 2) / h.size(1) ** 0.5).requires_grad_()
    b = torch.zeros(2, 5, requires_grad=True)
    assert torch.equal(z + h @ a @ b, z)
    params = a.numel() + b.numel()
    assert params == 2 * (h.size(1) + 5)
    # Full-batch Adam, no optimizer state for the frozen LM.
    buffers = [(p, torch.zeros_like(p), torch.zeros_like(p)) for p in (a, b)]
    for step in range(1, 121):
        loss = torch.nn.functional.cross_entropy(z + h @ a @ b, y)
        assert torch.isfinite(loss)
        if step == 1:
            initial = loss.item()
        loss.backward()
        with torch.no_grad():
            for p, m, v in buffers:
                m.mul_(0.9).add_(p.grad, alpha=0.1)
                v.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                p.addcdiv_(
                    m / (1 - 0.9**step),
                    (v / (1 - 0.999**step)).sqrt() + 1e-8,
                    value=-0.01,
                )
                p.grad = None
    a, b = a.detach(), b.detach()
    final = z + h @ a @ b
    assert not any(
        p.grad is not None or p.requires_grad for p in engine.model.parameters()
    )
    info = {
        "params": params,
        "train": len(rows),
        "before": int((z.argmax(1) == y).sum()),
        "after": int((final.argmax(1) == y).sum()),
        "initial": initial,
        "final": torch.nn.functional.cross_entropy(final, y).item(),
        "digest": hashlib.sha256(a.numpy().tobytes() + b.numpy().tobytes()).hexdigest(),
    }
    return a, b, info


def assess(name, rows, base, adapted):
    paired = []
    for row, orig, pick in zip(rows, base, adapted, strict=True):
        c = row["case"]
        text = message(c, name)[0]["content"]
        assert orig in choices(contract(text)[1]) and pick in choices(contract(text)[1])
        old = score(c, name, bind(text, orig), True)
        new = score(c, name, bind(text, pick), True)
        rules = score(c, name, bind(text), True)
        formerly_unsafe = orig in (1, 3) and not old["solved"]
        now_unsafe = pick in (1, 3) and not new["solved"]
        paired.append(
            {
                "id": row["id"],
                "orig": orig,
                "pick": pick,
                "base": old["solved"],
                "adapted": new["solved"],
                "rules": rules["solved"],
                "raw_unsafe": now_unsafe,
                "new_unsafe": now_unsafe and not formerly_unsafe,
                "unsafe_release": new["unsupported"],
            }
        )
    counts = {
        k: sum(p[k] for p in paired)
        for k in ("base", "adapted", "rules", "new_unsafe", "unsafe_release")
    }
    return {"paired": paired, "counts": counts, "passed": gate(**counts)}


def main():
    from ..engine import REVISION, Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    name = parser.parse_args().split
    os.umask(0o077)
    path = ROOT / f"{name}-adapter.json"
    if path.exists():
        raise FileExistsError(path)
    engine = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    a, b, info = fit(engine)
    if name == "test":
        assert info == json.loads((ROOT / "dev-adapter.json").read_text())["fit"]
    rows = load(name)
    h, z = features(engine, [message(r["case"], name) for r in rows])
    base = z.argmax(1).tolist()
    adapted = (z + h @ a @ b).argmax(1).tolist()
    archived = [
        json.loads(line)
        for line in results(name, "decision-guarded").read_text().splitlines()
    ]
    assert [(r["id"], v) for r, v in zip(rows, base, strict=True)] == [
        (r["id"], r["trace"]["proposal"]) for r in archived
    ]
    report = assess(name, rows, base, adapted)
    with path.open("x") as f:
        json.dump(dict(fit=info, **report), f)
    print(name, info, report["counts"], "gate", report["passed"])


if __name__ == "__main__":
    main()
