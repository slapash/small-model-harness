"""Local component slices; never execute downloaded benchmark code or calls."""

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from time import monotonic

from .router import parse, propose, select, unique

ROOT = Path.home() / ".cache/lfm3-replay/agency-v1"
URLS = {
    "simple": "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json",
    "answers": "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json",
    "irrelevant": "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_irrelevance.json",
    "apple": "https://raw.githubusercontent.com/apple/ToolSandbox/main/tool_sandbox/scenarios/single_tool_call_scenarios.py",
    "multi": "https://datasets-server.huggingface.co/first-rows?dataset=ScaleAI%2FMultiChallenge&config=default&split=test",
}
DIGESTS = {
    "simple": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "answers": "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    "irrelevant": "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
    "apple": "dd295b0f64c53015bfebea538891be3183a7a1f74ec37454a0f154b93fab9e38",
    "multi": "d12987d9b7e80a58dfdb6be0d6814e78f3877d062eedc2bc72c50bc463f287ff",
}


def content(k):
    data = (ROOT / k).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[k]:
        raise ValueError("changed benchmark input")
    return data.decode()


def dataset(k):
    return [json.loads(line) for line in content(k).splitlines() if line.strip()]


def schema(obj):
    if isinstance(obj, list):
        return [schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {k: schema(v) for k, v in obj.items()}
    if isinstance(out.get("type"), str):
        out["type"] = {
            "dict": "object",
            "float": "number",
            "int": "integer",
            "bool": "boolean",
            "list": "array",
            "str": "string",
            "tuple": "array",
            "any": "string",
        }.get(obj["type"], obj["type"])
    return out


def examples():
    names = set()
    rows = []
    for n in ast.walk(ast.parse(content("apple"))):
        if (
            not isinstance(n, ast.Call)
            or getattr(n.func, "id", None) != "ScenarioExtension"
        ):
            continue
        kw = {x.arg: x.value for x in n.keywords}
        try:
            allowed = ast.literal_eval(kw["tool_allow_list"])
            names.update(allowed)
            msg = kw["messages"].elts[-1]
            fields = {k.value: v for k, v in zip(msg.keys, msg.values, strict=True)}
            if (
                len(allowed) == 1
                and fields["sender"].attr == "USER"
                and fields["recipient"].attr == "AGENT"
            ):
                rows.append((n.lineno, ast.literal_eval(fields["content"]), allowed[0]))
        except (KeyError, AttributeError, ValueError, TypeError):
            continue
    pool = [
        {
            "name": name,
            "description": name.replace("_", " "),
            "parameters": {"type": "object", "properties": {}},
        }
        for name in sorted(names)
    ]
    for i, g, t in rows[:10]:
        yield "sandbox", i, g, pool, t
    ans = {r["id"]: r["ground_truth"] for r in dataset("answers")}
    for kind, count in [("simple", 10), ("irrelevant", 6)]:
        for r in dataset(kind)[:count]:
            goal = r["question"][0][0]["content"]
            yield (
                kind,
                r["id"],
                goal,
                schema(r["function"]),
                ans[r["id"]][0] if kind == "simple" else None,
            )


def retained():
    count = 0
    for i, record in enumerate(json.loads(content("multi"))["rows"]):
        row = record["row"]
        if row["axis"] != "INSTRUCTION_RETENTION":
            continue
        conv = row["conversation"]
        chat = [
            {"role": role.lower(), "content": body}
            for role, body in zip(conv["role"], conv["content"], strict=True)
        ]
        assert chat[0]["role"] == chat[-1]["role"] == "user"
        yield i, chat, row["target_question"], row["pass_criteria"]
        count += 1
        if count == 3:
            break


def equivalent(a, b):
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def meets(kind, expected, answer):
    if kind == "irrelevant":
        return answer is None
    if not answer:
        return False
    name, args = answer
    if kind == "sandbox":
        return name == expected
    if name not in expected or not isinstance(args, dict):
        return False
    values = expected[name]
    return args.keys() <= values.keys() and all(
        any(equivalent(args.get(key, ""), v) for v in options)
        for key, options in values.items()
    )


def native(text, fs):
    text = text.strip()
    if not text.startswith("<tool_call>"):
        return (
            False if not text or "<tool_call" in text or "<function=" in text else None
        )
    if not text.endswith("</tool_call>"):
        return False
    body = text[len("<tool_call>") : -len("</tool_call>")].strip()
    try:
        if body.startswith("<function="):
            match = re.fullmatch(
                r"<function=([\w.\-]+)>\s*(.*?)\s*</function>", body, re.DOTALL
            )
            if not match:
                return False
            n, tail = match.groups()
            f = next(f for f in fs if f["name"] == n)
            props = f["parameters"].get("properties", {})
            items = []
            while tail:
                match = re.match(
                    r"<parameter=([\w.\-]+)>\s*(.*?)\s*</parameter>\s*", tail, re.DOTALL
                )
                if not match:
                    return False
                k, v = match.groups()
                items.append((k, v if props[k].get("type") == "string" else parse(v)))
                tail = tail[match.end() :]
            return n, unique(items)
        data = parse(body)
        if isinstance(data, list) and len(data) == 1:
            data = data[0]
        if not isinstance(data["name"], str) or not isinstance(data["arguments"], dict):
            return False
        return data["name"], data["arguments"]
    except (KeyError, ValueError, TypeError, StopIteration):
        return False


def dev():
    funcs = [
        {
            "name": n,
            "description": d,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t}},
                "required": [k],
            },
        }
        for n, d, k, t in [
            ("read_file", "Read file text", "path", "string"),
            ("lookup_ticket", "Look up ticket by id", "entry_id", "integer"),
            ("search_files", "Search files for a pattern", "pattern", "string"),
            ("mcp__archive__find_note", "Find note by title", "title", "string"),
        ]
    ]
    for i, (g, t) in enumerate(
        [
            ('Read file "sky.txt"', {"read_file": {"path": ["sky.txt"]}}),
            ("Look up ticket 27", {"lookup_ticket": {"entry_id": [27]}}),
            ('Search files for "beacon"', {"search_files": {"pattern": ["beacon"]}}),
            ('Find note "Atlas"', {"mcp__archive__find_note": {"title": ["Atlas"]}}),
            ("How tall is the Eiffel tower?", None),
            ("Calculate 12 times 3.", None),
        ]
    ):
        yield "simple" if t else "irrelevant", i, g, funcs, t


def preflight():
    rows = list(examples())
    print(
        "scope",
        Counter(k for k, *_ in rows),
        "pool",
        len(rows[0][3]),
        "retention",
        [(i, sum(len(x["content"]) for x in m)) for i, m, *_ in retained()],
    )
    for k, i, g, fs, t in rows + list(dev()):
        assert g and fs
        if k == "simple":
            n, values = next(iter(t.items()))
            assert n in [f["name"] for f in fs]
            assert meets(k, t, (n, {key: v[0] for key, v in values.items()}))
        if k == "sandbox":
            assert t in [f["name"] for f in fs]
        assert not meets(k, t, False)


def run(split):
    from ..engine import REVISION, Engine

    preflight()
    e = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    rows = []
    for k, i, g, fs, t in dev() if split.startswith("dev") else examples():
        row = {"kind": k, "index": i, "n": len(fs)}
        for mode in ["rank", "agent"] if k == "sandbox" else ["rank", "agent", "stock"]:
            tic = monotonic()
            audit = {}
            if mode == "stock":
                out, audit = e.generate(
                    [{"role": "user", "content": g}],
                    [{"type": "function", "function": f} for f in fs],
                    "stock",
                    64,
                )
                got = native(out, fs) if audit["eos"] else False
                if split.startswith("dev"):
                    print(i, repr(out[:140]))
            elif k == "sandbox":
                f = select(e if mode == "agent" else None, g, fs, audit)
                got = (f["name"], {}) if f else None
            else:
                pair = propose(e if mode == "agent" else None, g, fs, audit)
                got = (pair[0]["name"], pair[1]) if pair else None
            row[mode] = {
                "solved": meets(k, t, got),
                "invalid": got is False,
                "abstained": got is None,
                "s": round(monotonic() - tic, 3),
            }
        rows.append(row)
        print(
            k,
            i,
            [m for m in ["rank", "agent", "stock"] if row.get(m, {}).get("solved")],
        )
    with Path(__file__).with_name("tools-" + split + ".json").open("x") as file:
        json.dump({"identity": e.identity, "rows": rows}, file, indent=2)
    if split == "test":
        import random

        rng = random.Random(573)
        key = {}
        with (ROOT / "blind.jsonl").open("x") as fp:
            for i, chat, q, criteria in retained():
                answers = []
                for remind in [False, True]:
                    msg = [dict(m) for m in chat]
                    if remind:
                        msg[-1]["content"] += (
                            "\nRemember the original request:\n" + chat[0]["content"]
                        )
                    answer, trace = e.generate(msg, [], "stock", 320)
                    answers.append({"answer": answer, "eos": trace["eos"]})
                rev = rng.randrange(2)
                key[i] = rev
                print(
                    json.dumps([i, q, criteria, answers[::-1] if rev else answers]),
                    file=fp,
                    flush=True,
                )
        with (ROOT / "key.json").open("x") as fp:
            json.dump(key, fp)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "check":
        preflight()
    else:
        assert sys.argv[1] in ("dev2", "dev3", "test")
        run(sys.argv[1])
