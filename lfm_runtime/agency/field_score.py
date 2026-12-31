"""Offline scorer. Never import the downloaded benchmarks or expose their text in the report."""

import hashlib
import json
import math
import os
import secrets
import statistics
import sys

from . import field as F
from . import field_job as J
from . import field_transfer as T

ROOT = F.bench.ROOT
SOURCE = "91bbbf9f8332efb3a77dfe5835b21f80df4f2a36a44cb73858bdb6a61b9f5533"
CHAT = ("stock", "reminder")


def require(ok):
    if not ok:
        raise ValueError("invalid or incomplete field receipt")


def paired(before, after):
    require(len(before) == len(after) > 0)
    f = sum(not a and b for a, b in zip(before, after, strict=True))
    b = sum(a and not c for a, c in zip(before, after, strict=True))
    n = f + b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(f, b) + 1)) / 2**n)
    return {"fixed": f, "broken": b, "p_exact": p}


def passes(d):
    return all(d["all"]["agent"] > d["all"][a] for a in ("stock", "rules")) and all(
        d[k]["agent"] >= d[k]["stock"] for k in ("simple", "multiple")
    )


def telemetry(r, limit):
    dur = r["seconds"]
    p = r["prompt"]
    c = r["completion"]
    tr = r["trace"]
    require(
        type(c) is int
        and type(p) is int
        and p >= 0
        and 0 <= c <= limit
        and math.isfinite(dur)
        and dur >= 0
    )
    require(r["arm"] != "rules" or not (p or c or tr))
    require(
        (bool(tr) and type(tr.get("eos")) is bool) or r["arm"] in ("agent", "rules")
    )
    choice = int(p > tr.get("prompt", 0))
    require(not choice or r["arm"] == "agent")
    require(c == tr.get("completion", 0) + choice and p >= tr.get("prompt", 0))
    return {
        "cap": not tr.get("eos", True),
        "prompt": p,
        "completion": c,
        "seconds": dur,
        "model": int(p > 0),
        "generations": int(bool(tr)),
        "selections": choice,
    }


def check(jobs, rows, src):
    require(
        src == SOURCE
        and len(jobs) == len(rows) == 351
        and len(J.validate(jobs, rows, src)) == 351
    )
    limits = {j["id"]: j.get("limit", F.LIMIT) for j in jobs}
    for row in rows:
        for r in row["runs"]:
            telemetry(r, limits[row["id"]])
    require(sum(len(x["runs"]) for x in rows) == 993)


def read():
    jobs = J.requests()
    src = F.digest({"files": J.sources(), "requests": F.digest(jobs)})
    raw = (ROOT / "field-complete.jsonl").read_bytes()
    meta = json.loads((ROOT / "field-batches.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == meta["sha"])
    lines = raw.splitlines(keepends=True)
    offset = 0
    for part in meta["batches"]:
        n = part["count"]
        h = part["run"]
        ident = h["identity"]
        require(n > 0 and h["source"] == src and part["rc"] in (0, 124))
        require(
            ident["trainable"] == 0
            and ident["params"] == 1728801536
            and ident["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
        )
        require(
            ident["sha256"]
            == "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
            and ident["greedy"]
            and not ident["thinking"]
            and ident["attention"] == "sdpa"
            and ident["dtype"] == "torch.bfloat16"
        )
        require(
            hashlib.sha256(b"".join(lines[offset : offset + n])).hexdigest()
            == part["sha"]
        )
        offset += n
    require(offset == len(lines) and meta["batches"][-1]["rc"] == 0)
    rows = list(map(json.loads, lines))
    check(jobs, rows, src)
    return {x["id"]: {r["arm"]: r for r in x["runs"]} for x in rows}, meta["sha"]


def questions(chats, records):
    return {
        i + ":" + a: {
            "rubric": tag,
            "messages": ms,
            "answer": records[i + ":" + a]["text"],
        }
        for k, i, ms, tag in chats
        if k == "multi"
        for a in CHAT
    }


def hide(chats, records):
    q = questions(chats, records)
    ids = list(q)
    secrets.SystemRandom().shuffle(ids)
    key = {secrets.token_hex(4): i for i in ids}
    require(len(key) == len(q))
    return {x: q[i] for x, i in key.items()}, key


def reveal(chats, records, exam, key, marks):
    q = questions(chats, records)
    require(
        set(key) == set(exam) == set(marks)
        and len(key) == len(q)
        and set(key.values()) == set(q)
    )
    require(all(exam[x] == q[i] and type(marks[x]) is bool for x, i in key.items()))
    return {i: marks[x] and records[i]["trace"]["eos"] for x, i in key.items()}


def summarize(items, arms):
    out = {"n": len(items)}
    bits = {a: [v[a]["ok"] for v in items] for a in arms}
    for a in arms:
        rows = [v[a] for v in items]
        dur = [r["seconds"] for r in rows]
        out[a] = {k: sum(r[k] for r in rows) for k in rows[0]}
        out[a].update(
            mean_s=statistics.mean(dur), median_s=statistics.median(dur), max_s=max(dur)
        )
    out["vs"] = {a: paired(bits[a], bits[arms[-1]]) for a in arms[:-1]}
    return out


def tool_scores(cases, records):
    data = {}
    answers = {a: {} for a in F.ARMS}
    for case in cases:
        k, i, _, _, t = case
        stats = {}
        for a in F.ARMS:
            r = records[i][a]
            got = F.result(case, r)
            answers[a][i] = got
            grade = (
                F.grade(case, r)
                if k not in ("tau", "apple")
                else {
                    "ok": T.success(k, t, got),
                    "invalid": got is False,
                    "withheld": got is None,
                }
            )
            require(not grade["ok"] or got is not False)
            stats[a] = {**grade, **telemetry(r, F.LIMIT), "call": bool(got)}
        data.setdefault(k, []).append(stats)
    return data, answers


def score(records, marks):
    data, _ = tool_scores(F.panel(), records)
    require(
        {k: len(v) for k, v in data.items()}
        == {"simple": 100, "multiple": 100, "irrelevant": 100}
    )
    bfcl = {k: summarize(v, F.ARMS) for k, v in data.items()}
    req = data["simple"] + data["multiple"]
    bfcl["required"] = summarize(req, F.ARMS)
    bfcl["all"] = summarize(req + data["irrelevant"], F.ARMS)
    gate = passes({k: {a: d[a]["ok"] for a in F.ARMS} for k, d in bfcl.items()})
    cases = T.actions()
    extra, answers = tool_scores(cases, records)
    final = {a: T.effects(cases, answers[a]) for a in F.ARMS}
    tasks = [{a: k in final[a] for a in F.ARMS} for k in T.CUSTOMERS]
    for k, i, ms, tag in T.chats():
        item = {}
        for a in CHAT:
            key = i + ":" + a
            r = records[key][a]
            tel = telemetry(r, 512 if k == "ifeval" else 768)
            ok = (
                T.strict(tag, r["text"], r["trace"]["eos"])
                if k == "ifeval"
                else marks[key]
            )
            item[a] = dict(ok=ok, **tel)
        extra.setdefault(k, []).append(item)
    transfer = {
        k: summarize(v, F.ARMS if k in ("apple", "tau") else CHAT)
        for k, v in extra.items()
    }
    transfer["tau_tasks"] = {"n": len(tasks), **{a: len(v) for a, v in final.items()}}
    return {"gate": gate, "bfcl": bfcl, "transfer": transfer}, {
        **data,
        **extra,
        "tau_tasks": tasks,
    }


def save(name, obj):
    with (ROOT / ("field-" + name + ".json")).open("x") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, allow_nan=False)


def main(mode):
    os.umask(0o077)
    records, sha = read()
    chats = T.chats()
    chat = {
        i: next(iter(rs.values())) for i, rs in records.items() if i.startswith("mc:")
    }
    if mode == "blind":
        exam, key = hide(chats, chat)
        save("key", key)
        save("blind", exam)
        print("blind", len(exam), F.digest(exam))
        return
    require(mode in ("score", "audit"))

    def load(name):
        return json.loads((ROOT / ("field-" + name + ".json")).read_text())

    marks = reveal(chats, chat, load("blind"), load("key"), load("marks"))
    report, anon = score(records, marks)
    report.update(
        source=SOURCE,
        raw_sha256=sha,
        anonymous_digest=F.digest(anon),
        blind_digest=F.digest(load("blind")),
        marks_digest=F.digest(load("marks")),
    )
    if mode == "score":
        save("anonymous", anon)
        save("report", report)
    require(load("anonymous") == anon and load("report") == report)
    print(
        "verified",
        sha,
        report["gate"],
        {a: report["bfcl"]["all"][a]["ok"] for a in F.ARMS},
    )


if __name__ == "__main__":
    main(sys.argv[1])
