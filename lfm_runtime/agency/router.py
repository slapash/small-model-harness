"""Capability routing; the caller, never the model server, executes a tool."""

import json
import os
import re
import uuid

from jsonschema import Draft202012Validator, SchemaError

from .intent import contract

META = {"hermes_tool_search", "tool_search", "tool_describe", "tool_call"}
DENY = {
    "terminal",
    "execute_code",
    "patch",
    "write_file",
    "browser_exec",
    "delegate_task",
    "manage_connections",
    "memory",
    "skill_manage",
}


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=unique)


def safe(schema):
    if isinstance(schema, list):
        return all(map(safe, schema))
    if isinstance(schema, dict):
        return all(
            k
            not in {
                "$ref",
                "$dynamicRef",
                "$recursiveRef",
                "pattern",
                "patternProperties",
            }
            and safe(v)
            for k, v in schema.items()
        )
    return True


def grounded(value, text):
    if isinstance(value, dict):
        return all(grounded(x, text) for x in value.values())
    if isinstance(value, list):
        return all(grounded(x, text) for x in value)
    if isinstance(value, str):
        return bool(value.strip()) and bool(
            re.search(r"(?<![\w/.-])" + re.escape(value) + r"(?![\w/-]|\.\w)", text)
        )
    if type(value) in (float, int):
        return value in numbers(text)
    return json.dumps(value) in text.lower().split()


def numbers(text):
    return [
        float(s) if "." in s else int(s)
        for s in re.findall(r"(?<![\w.\-+])[-+]?\d+(?:\.\d+)?(?!\w|\.\d)", text)
    ]


def valid(f, args, text):
    try:
        s = f["parameters"]
        if (
            not isinstance(s, dict)
            or s.get("type") != "object"
            or not isinstance(args, dict)
            or args.keys() - s.get("properties", {}).keys()
            or not safe(s)
        ):
            return False
        Draft202012Validator.check_schema(s)
        return Draft202012Validator(s).is_valid(args) and grounded(args, text)
    except (
        KeyError,
        TypeError,
        ValueError,
        SchemaError,
        AttributeError,
        RecursionError,
    ):
        return False


def words(x):
    return set(re.findall("[a-z0-9]+", x.lower())) - {"my", "the", "on", "in", "at", "to", "of", "for", "by", "as", "is", "i", "a", "an", "and", "can", "you", "please", "with"}


def rank(goal, funcs):
    q = words(goal)

    def score(f):
        name = f["name"]
        return (
            int(name in goal.split()),
            3 * len(words(name) & q) + len(q & words(f.get("description", "")[:400])),
        )

    return sorted(funcs, key=score, reverse=True)


def select(engine, goal, funcs, audit):
    pool = rank(goal, funcs)[:6]
    if not pool:
        return None
    if engine is None:
        return pool[0]
    import torch

    labels = "ABCDEFG"[: len(pool) + 1]
    index = [engine.tok.encode(x, add_special_tokens=False) for x in labels]
    assert all(len(x) == 1 for x in index) and len({x[0] for x in index}) == len(labels)
    options = [
        f"{x}: {f['name']} {f.get('description', '')[:128]}"
        for x, f in zip(labels[:-1], pool, strict=True)
    ]
    prompt = (
        "Choose the best matching tool. Reply only with its letter.\n"
        + "\n".join(options)
        + f"\n{labels[-1]}: No matching tool\nRequest: "
        + goal
    )
    _, ids, _ = engine.template([{"role": "user", "content": prompt}], [])
    if len(ids) > 2048:
        return None
    with torch.inference_mode():
        log = (
            engine.model(torch.tensor([ids]), use_cache=False, logits_to_keep=1)
            .logits[0, -1, [x[0] for x in index]]
            .float()
        )
    audit["prompt"] = audit.get("prompt", 0) + len(ids)
    audit["completion"] = audit.get("completion", 0) + 1
    return (pool + [None])[int(log.argmax())]


def literal(f, goal):
    s = f["parameters"]
    props = s.get("properties", {})
    required = s.get("required", [])
    if not props:
        return {}
    if len(required) != 1:
        return None
    k = required[0]
    kind = props.get(k, {}).get("type")
    if kind in ("integer", "number"):
        values = numbers(goal)
    elif kind == "string":
        values = re.findall(r"""[`"]([^`"\n]+)[`"]""", goal)
        if not values and k in ("path", "file", "filename", "file_path"):
            values = re.findall(r"(?<!\S)[\w./-]+\.\w+(?=[,.:;]?\s|\.?$)", goal)
    else:
        return None
    return {k: values[0]} if len(values) == 1 else None


def propose(engine, goal, funcs, audit):
    f = select(engine, goal, funcs, audit)
    if not f:
        return None
    audit["selected"] = f["name"]
    args = literal(f, goal)
    if valid(f, args, goal):
        return f, args
    if engine is None or re.search(r"\b\d+ or \d+\b", goal):
        return None
    prompt = (
        "Extract the requested arguments as one JSON object only. Copy values from the request. Do not guess. If incomplete output null.\n"
        + json.dumps(f, ensure_ascii=False)
        + "\nRequest: "
        + goal
    )
    if len(prompt) > 5000:
        return None
    raw, info = engine.generate([{"role": "user", "content": prompt}], [], "stock", 64)
    for k in ("prompt", "completion"):
        audit[k] = audit.get(k, 0) + info[k]
    try:
        args = parse(raw.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        return None
    if valid(f, args, goal):
        return f, args
    return None


def history(messages):
    hist = []
    pending = {}
    seen = set()
    for m in messages:
        if m["role"] == "user":
            hist = []
            pending = {}
            seen = set()
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                i = c["id"]
                f = c["function"]
                if not i or i in seen:
                    raise ValueError("duplicate call")
                seen.add(i)
                pending[i] = (f["name"], parse(f["arguments"]))
        elif m["role"] == "tool":
            i = m["tool_call_id"]
            if i not in pending:
                raise ValueError("unmatched receipt")
            name, args = pending.pop(i)
            if m.get("name", name) != name:
                raise ValueError("wrong tool")
            try:
                body = parse(m["content"])
            except ValueError:
                body = m["content"]
            hist.append((name, args, body))
    if pending:
        raise ValueError("unresolved calls")
    return hist


def state(hist):
    if not hist:
        return "pending"
    name, _, body = hist[-1]
    if not isinstance(body, dict):
        return "observed"
    if (
        body.get("error")
        or body.get("success") is False
        or body.get("status") in ("failed", "error", "cancelled")
    ):
        return "failed"
    if body.get("status") in ("running", "pending", "started", "queued"):
        return "pending"
    code = body.get("exit_code")
    if type(code) is int:
        if code != 0:
            return "failed"
        if (
            name == "run_tests"
            and body.get("status") in (None, "completed", "done", "success", "passed")
            and not body.get("failed")
        ):
            return "passed"
    return "observed"


def call(name, args):
    return {
        "id": "call_" + uuid.uuid4().hex[:16],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def emit(f, args, text, hist, allowed):
    name = f["name"]
    if (
        name not in allowed
        or name in DENY | META
        or not valid(f, args, text)
        or any(n == name and a == args for n, a, _ in hist)
    ):
        return None
    return call(name, args)


def descriptions(body):
    if isinstance(body, list):
        for v in body:
            yield from descriptions(v)
    elif isinstance(body, dict):
        if isinstance(body.get("name"), str):
            yield body
        else:
            for v in body.values():
                yield from descriptions(v)


def route(engine, goal, tools, hist, allowed, audit):
    by = {f["name"]: f for f in tools}
    if len(tools) != len(by):
        raise ValueError("duplicate tool")
    if len(hist) >= 5:
        return None
    if hist and state(hist) in ("failed", "pending"):
        return None
    if hist and hist[-1][0] not in META:
        return None
    if hist and hist[-1][0] == "tool_call":
        return None
    if hist:
        prev, params, body = hist[-1]
        options = [x for x in descriptions(body) if x["name"] in allowed - DENY - META]
        if prev in ("tool_search", "hermes_tool_search") and "tool_describe" in by:
            best = select(engine, goal, options, audit)
            if best:
                return call("tool_describe", {"names": [best["name"]]})
        if prev == "tool_describe" and "tool_call" in by:
            pool = [
                x for x in options if x["name"] in params["names"] and "parameters" in x
            ]
            p = propose(engine, goal, pool, audit)
            if p and emit(*p, goal, hist, allowed):
                return call(
                    "tool_call", {"calls": [{"name": p[0]["name"], "arguments": p[1]}]}
                )
        return None
    p = propose(engine, goal, [f for f in tools if f["name"] not in META], audit)
    if p:
        return emit(*p, goal, hist, allowed)
    search = next((n for n in ("hermes_tool_search", "tool_search") if n in by), None)
    if search and allowed - by.keys() and not audit.get("selected"):
        return call(search, {"queries": [goal[:180]]})
    return None


def respond(engine, messages, tools, limit):
    audit = {"prompt": 0, "completion": 0, "eos": True}

    def answer(s):
        return {"role": "assistant", "content": s}, audit

    users = [m["content"] for m in messages if m["role"] == "user"]
    if not users or not all(isinstance(u, str) for u in users):
        raise ValueError("text requests only")
    intent = contract(users)
    goal = intent["goal"]
    hist = history(messages)
    audit["state"] = state(hist)
    if not tools and not hist:
        text, info = engine.generate(messages, [], "stock", limit)
        audit.update(info)
        return answer(text)
    allowed = set(filter(None, os.environ.get("LFM_TRUSTED_READS", "").split(",")))
    if (
        re.search(
            r"\b(?:don't|do not|never|without)\s+(?:use|call|read|open|run|search|look)\b",
            goal,
            re.IGNORECASE,
        )
        or intent["tentative"]
    ):
        return answer(
            "I have not called a tool. Which action, if any, do you want me to take?"
        )
    c = route(engine, goal, [t["function"] for t in tools], hist, allowed, audit)
    if c:
        return {"role": "assistant", "content": None, "tool_calls": [c]}, audit
    if audit["state"] == "passed":
        return answer("The latest test run exited with code 0.")
    if hist and audit["state"] in ("failed", "pending"):
        return answer(
            "Last operation: " + audit["state"] + ". Completion is not verified."
        )
    if hist and hist[-1][0] not in META - {"tool_call"}:
        raw = json.dumps(hist[-1][2], ensure_ascii=False)
        return answer(
            "Tool observation (not independent verification): "
            + raw[:1200]
            + (" [truncated]" if len(raw) > 1200 else "")
        )
    return answer(
        "I could not verify an allowed call. Which read-only tool and exact arguments should I use?"
    )
