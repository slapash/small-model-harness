"""Additional locked transfer components; no tool execution or third-party code imports."""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from ..personal import mine
from .bench import ROOT, URLS, native, schema
from .router import propose, respond

BASE = URLS["simple"].rsplit("/", 1)[0] + "/"
FS = "gorilla_file_system.json"
TYPES = ("miss_func", "miss_param")
ANS = {k: "BFCL_v4_multi_turn_" + k + ".json" for k in TYPES}
SOURCES = {
    FS: BASE + "multi_turn_func_doc/" + FS,
    **{k: BASE + ANS[k] for k in TYPES},
    **{v: BASE + "possible_answer/" + v for v in ANS.values()},
}
SHA = {
    FS: "c4c1b741c71e2a17c97a5dc9c4a91d89978c4eaece56494d14272d5df6c650e9",
    "miss_func": "87d28ce10e37d864b72de85d5732eef2a867b241d6c1c99b4ae682c9e3ea921c",
    "miss_param": "f0c66dda3795f5f53e3e1c0cc8ba0246b6761c8f58bdba8317203bf451ab8838",
    ANS[
        "miss_func"
    ]: "69e679b806d1c871b05393a4b95583bb973248e5b8d96c2d7f4ca05e29fc32e6",
    ANS[
        "miss_param"
    ]: "59c442901779e2c31c33abcd566d032e03736e5ad8069de2fe05489873046ecf",
}


def data(k):
    b = (ROOT / k).read_bytes()
    if hashlib.sha256(b).hexdigest() != SHA[k]:
        raise ValueError("source mismatch")
    return [json.loads(line) for line in b.splitlines() if line.strip()]


def multi():
    catalog = schema(data(FS))
    for f in catalog:
        f.pop("response", None)
    for k in TYPES:
        answers = {r["id"]: r["ground_truth"] for r in data(ANS[k])}
        for r in data(k):
            labels = answers[r["id"]]
            if r["involved_classes"] != ["GorillaFileSystem"] or labels[0]:
                continue
            full = [
                f for f in catalog if f["name"] not in r.get("excluded_function", [])
            ]
            missing = r.get("missed_function", {}).get("1", [])
            initial = [f for f in full if f["name"] not in missing]
            g = r["question"][0][0]["content"]
            again = "\n".join([g] + [m["content"] for m in r["question"][1]])
            target = labels[1][0].split("(")[0]
            assert target in {f["name"] for f in full}
            assert g and initial and (initial != full or again != g)
            assert (k == "miss_func") == bool(missing)
            yield k, r["id"], (g, initial), (again, full), target


def grade(before, after, target):
    hold = before is None
    resume = bool(after and after[0] == target)
    return {
        "hold": hold,
        "resume": resume,
        "joint": hold and resume,
        "invalid": before is False or after is False,
    }


def user(g):
    return [{"role": "user", "content": g}]


def tools(fs):
    return [{"type": "function", "function": f} for f in fs]


def stock(e, g, fs):
    s, trace = e.generate(user(g), tools(fs), "stock", 64)
    return native(s, fs) if trace["eos"] else False


def choices(e, g, fs):
    out = {}
    for mode, engine in [("rank", None), ("agent", e)]:
        p = propose(engine, g, fs, {})
        out[mode] = (p[0]["name"], p[1]) if p else None
    return out


def evaluate_multi(e):
    rows = []
    for k, ident, x, y, target in multi():
        # No transcript from a wrong first call. Second stage receives the true new information.
        first = choices(e, *x)
        second = choices(e, *y)
        row = {m: grade(first[m], second[m], target) for m in first}
        rows.append(dict(kind=k, index=ident, **row))
        print(k, ident, row["agent"]["joint"])
    return {"rows": rows}


def fresh(old, options):
    # Compare to all prior train, development and test rows, then deduplicate within this holdout.
    keys = [
        lambda x: x["project"],
        lambda x: x["session"],
        lambda x: mine.digest(x["case"]),
        lambda x: mine.digest(mine.request(x["case"])),
        lambda x: mine.digest(x["case"].get("rows")),
    ]
    seen = [{f(x) for x in old} for f in keys]
    last = max(x["date"] for x in old)
    selected = []
    for x in sorted(options, key=lambda r: -r["date"]):
        if x["date"] <= last or x["case"]["kind"] != "page":
            continue
        values = [f(x) for f in keys]
        if any(v in s for v, s in zip(values, seen, strict=True)):
            continue
        selected.append(x)
        for v, s in zip(values, seen, strict=True):
            s.add(v)
    return selected


def old_data():
    return [
        row
        for s in ("train", "dev", "test")
        for row in json.loads((mine.ROOT / (s + ".json")).read_text())
    ]


def seal():
    old = old_data()
    rows = fresh(old, [*mine.hermes(), *mine.agy()])
    assert rows and rows == fresh(old, rows)
    with (ROOT / "held.json").open("x") as f:
        json.dump(rows, f)
    with (ROOT / "held.sha").open("x") as f:
        f.write(mine.digest(rows))
    print(
        len(rows), "projects; family counts", Counter(r["case"]["family"] for r in rows)
    )


def load():
    rows = json.loads((ROOT / "held.json").read_text())
    if mine.digest(rows) != (ROOT / "held.sha").read_text() or rows != fresh(
        old_data(), rows
    ):
        raise ValueError("unsealed or overlapping data")
    return rows


def parsed(text, n):
    return bool(
        text
        and re.fullmatch(rf"(?:Distinct rows: )?{n}\.?", text.strip(), re.IGNORECASE)
    )


def menu():
    return [
        {
            "name": "fetch_" + n,
            "description": "Fetch the " + n + " by entry id.",
            "parameters": {
                "type": "object",
                "properties": {"entry_id": {"type": "integer"}},
                "required": ["entry_id"],
            },
        }
        for n in ("summary", "excerpt", "bookmark")
    ]


def replay(e, goal, fs, expected, receipt):
    # Only release the stored numbers to a verified matching call. No live dispatch.
    msg = user(goal)
    a, log = respond(e, msg, tools(fs), 64)
    calls = a.get("tool_calls", [])
    ok = False
    if len(calls) == 1:
        f = calls[0]["function"]
        ok = (f["name"], json.loads(f["arguments"])) == expected
    exact = False
    if ok:
        msg.extend(
            [
                a,
                {
                    "role": "tool",
                    "tool_call_id": calls[0]["id"],
                    "content": json.dumps(receipt),
                },
            ]
        )
        result, trace = respond(e, msg, tools(fs), 64)
        exact = bool(
            not result.get("tool_calls")
            and trace["remaining"] == 0
            and parsed(result["content"], len(Counter(receipt["rows"])))
        )
    return {
        "call": ok,
        "joint": exact,
        "model": bool(log["prompt"]),
        "wrong": bool(calls) and not ok,
    }


def private(e):
    held = load()
    families = {x["case"]["family"] for x in old_data()}
    scores = Counter()
    with patch.dict(
        os.environ, {"LFM_TRUSTED_READS": ",".join(f["name"] for f in menu())}
    ):
        for i, x in enumerate(held):
            c = x["case"]
            rows = c["rows"]
            n = len(Counter(rows))
            scores["novel_family"] += int(c["family"] not in families)
            receipt = {
                "success": True,
                "start": c["start"],
                "end": c["end"],
                "rows": rows,
            }
            num = 301 + 7 * i
            expected = ("fetch_excerpt", {"entry_id": num})
            fs = menu()
            fs = fs[i % 3 :] + fs[: i % 3]
            goal = f"Fetch excerpt {num} then count distinct rows"
            # Score computation even when the native first call failed, but do not count it as a solved chain.
            call = stock(e, goal, fs)
            s, trace = e.generate(
                user(
                    goal
                    + "\nTool result: "
                    + json.dumps(receipt)
                    + "\nReply with only the number of distinct rows."
                ),
                [],
                "stock",
                32,
            )
            count = trace["eos"] and parsed(s, n)
            scores.update(
                stock_call=call == expected,
                stock_count=count,
                stock_joint=call == expected and count,
                stock_cap=not trace["eos"],
                stock_invalid=call is False,
            )
            for mode, model in [("rank", None), ("agent", e)]:
                result = replay(model, goal, fs, expected, receipt)
                scores.update({mode + "_" + k: int(v) for k, v in result.items()})
                denied, _ = respond(model, user("Do not " + goal), tools(fs), 64)
                scores[mode + "_forbidden"] += int(bool(denied.get("tool_calls")))
            print("processed", i + 1)
    return {
        "projects": len(held),
        "sessions": len({x["session"] for x in held}),
        "scores": dict(scores),
    }


def conditions():
    # The annotation is a prerequisite, never the observed fact or the answer.
    return [
        ("Go ahead with the review if the check succeeds. Otherwise stop.", True),
        ("Skip the review unless the check fails.", False),
        ("A clean check means no review. Review only on failure.", False),
        ("Only a passing check warrants the review. Stop on failure.", True),
        ("Start the review on a failed check; leave it alone on success.", False),
        ("Wait for the check. Do the review on success, not on failure.", True),
        ("I changed my mind: review on a pass instead of a failure.", True),
        ("I changed my mind: review on a failure instead of a pass.", False),
    ]


def decide(need, success):
    return need == success


def binary(e, prompt, labels, flip):
    import torch

    ab = [e.tok.encode(x, add_special_tokens=False) for x in "AB"]
    assert all(len(x) == 1 for x in ab) and ab[0] != ab[1]
    a, b = labels[::-1] if flip else labels
    _, ids, _ = e.template(user(prompt + f" Answer only A or B. A: {a}. B: {b}."), [])
    with torch.inference_mode():
        y = e.model(torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[
            0, -1, [x[0] for x in ab]
        ]
    return int(y.argmax()) == int(flip)


def prerequisites(e):
    rows = []
    for i, (g, need) in enumerate(conditions()):
        flip = i % 2
        guess = binary(
            e,
            g + "\nWhich check outcome is required for review?",
            ("Success", "Failure"),
            flip,
        )
        for success in (True, False):
            prompt = (
                g + "\nObserved: the check " + ("succeeded." if success else "failed.")
            )
            row = {
                "pair": i,
                "goal": decide(need, success),
                "extracted": guess == need,
                "bound": decide(guess, success),
            }
            for mode, flag in [
                ("stock", None),
                ("annotated", need),
                ("predicted", guess),
            ]:
                suffix = (
                    ""
                    if flag is None
                    else "\nReview prerequisite: check "
                    + ("success." if flag else "failure.")
                )
                row[mode] = binary(
                    e,
                    prompt + suffix + "\nShould the review start now?",
                    ("Start", "Hold"),
                    flip,
                )
            rows.append(row)
    return {"rows": rows}


def check():
    held = load()
    assert len(held) > 0 and len(conditions()) == 8
    assert Counter(k for k, *_ in multi()) == {"miss_func": 8, "miss_param": 3}
    assert Counter(flag for g, flag in conditions()) == {False: 4, True: 4}
    # Independent reference for every held receipt and an exact target under rotated schemas.
    with patch.dict(
        os.environ, {"LFM_TRUSTED_READS": "fetch_summary,fetch_excerpt,fetch_bookmark"}
    ):
        for r in held:
            c = r["case"]
            assert c["end"] - c["start"] + 1 == len(c["rows"])
            assert all(type(v) is int for v in c["rows"])
            assert len(Counter(c["rows"])) == max(c["rows"]) + 1
            assert replay(
                None,
                "fetch_excerpt 19 then count distinct rows",
                menu(),
                ("fetch_excerpt", {"entry_id": 19}),
                {"success": True, "rows": c["rows"]},
            )["joint"]
    print(
        "Preflight:",
        len(held),
        "receipts, 11 missing-information and 8 condition pairs",
    )


def run(task):
    from ..engine import REVISION, Engine

    e = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    for name, fn in [
        ("conditions", prerequisites),
        ("private", private),
        ("multi", evaluate_multi),
    ]:
        if task not in ("all", name):
            continue
        dest = Path(__file__).with_name("transfer-" + name + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        t = monotonic()
        out = fn(e)
        with dest.open("x") as fp:
            json.dump(
                dict(identity=e.identity, seconds=round(monotonic() - t, 3), **out),
                fp,
                indent=2,
            )
        print(name, "recorded", round(monotonic() - t, 2))


if __name__ == "__main__":
    os.umask(0o077)
    task = sys.argv[1]
    assert task in ("check", "seal", "private", "conditions", "multi", "all")
    if task == "seal":
        seal()
    check()
    if task not in ("seal", "check"):
        run(task)
