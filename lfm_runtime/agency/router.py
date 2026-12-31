"""Capability routing; the caller, never the model server, executes a tool."""

import json
import os
import re
import uuid

from jsonschema import Draft202012Validator, SchemaError

from .control import CLAIM, compute, followup, plan, state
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
    obj = json.loads(text, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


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
            and (
                all(map(safe, v.values()))
                if k == "properties" and isinstance(v, dict)
                else safe(v)
            )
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
    return set(re.findall("[a-z0-9]+", x.lower())) - {
        "my",
        "the",
        "on",
        "in",
        "at",
        "to",
        "of",
        "for",
        "by",
        "as",
        "is",
        "i",
        "a",
        "an",
        "and",
        "can",
        "you",
        "please",
        "with",
    }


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

    def overlap(f):
        return len(
            words(goal) & words(f["name"] + " " + f.get("description", "")[:400])
        )

    # Never let the label prior displace the only tool with a grounded object name.
    anchors = words(goal) & words(pool[0]["name"]) - {
        "get",
        "read",
        "list",
        "lookup",
        "find",
        "retrieve",
        "search",
        "fetch",
        "show",
        "id",
        "mcp",
        "tool",
    }
    named = any(x.isalpha() and len(x) > 2 for x in anchors)
    if (
        engine is None
        or pool[0]["name"] in goal.split()
        or ((named or overlap(pool[0]) >= 2) and not any(overlap(x) for x in pool[1:]))
    ):
        return pool[0] if overlap(pool[0]) else None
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


def assignments(text):
    decoder = json.JSONDecoder(object_pairs_hook=unique)
    values = []
    pos = 0
    for m in re.finditer(r"\b(\w+)\s*=\s*", text):
        if m.start() < pos:
            continue
        val, pos = decoder.raw_decode(text, m.end())
        if text[pos:] and not re.match(r"(?:[\s,;]|\.$)", text[pos:]):
            raise ValueError("partial assignment")
        values.append((m[1], val))
    return unique(values)


def propose(engine, goal, funcs, audit):
    f = select(engine, goal, funcs, audit)
    if not f:
        return None
    audit["selected"] = f["name"]
    if f["name"] == goal.strip() and f["parameters"].get("required"):
        return None
    if re.search(r"\b\w+\s*=", goal):
        try:
            args = assignments(goal)
        except ValueError:
            return None
        return (f, args) if valid(f, args, goal) else None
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
    if not info["eos"]:
        return None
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
            if pending:
                raise ValueError("unresolved prior turn")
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
    if not isinstance(body, dict) or not isinstance(body.get("tools"), dict):
        return
    for name, fields in body["tools"].items():
        if isinstance(fields, dict) and isinstance(fields.get("description", ""), str):
            yield dict(fields, name=name)


def bridge(by, name, args):
    if name not in by:
        return None
    # Arguments here are constructed, not sampled. The inner invocation is separately checked.
    s = by[name]["parameters"]
    if (
        not safe(s)
        or s.get("type") != "object"
        or args.keys() - s.get("properties", {}).keys()
    ):
        return None
    Draft202012Validator.check_schema(s)
    if Draft202012Validator(s).is_valid(args):
        return call(name, args)
    return None


def route(engine, goal, tools, hist, allowed, audit):
    by = {f["name"]: f for f in tools}
    if len(tools) != len(by):
        raise ValueError("duplicate tool")
    trusted = allowed - DENY - META
    if not trusted or len(hist) > 2:
        return None
    if hist:
        prev, params, body = hist[-1]
        if state(hist) in ("failed", "pending", "conflict"):
            return None
        options = [x for x in descriptions(body) if x["name"] in trusted - by.keys()]
        if prev in ("tool_search", "hermes_tool_search") and len(hist) == 1:
            best = select(engine, goal, options, audit)
            if best:
                return bridge(by, "tool_describe", {"names": [best["name"]]})
        if (
            prev == "tool_describe"
            and len(hist) == 2
            and hist[0][0] in ("tool_search", "hermes_tool_search")
        ):
            found = {x["name"] for x in descriptions(hist[0][2])}
            pool = [
                x
                for x in options
                if [x["name"]] == params.get("names")
                and x["name"] in found
                and "parameters" in x
            ]
            p = propose(engine, goal, pool, audit)
            if p and emit(*p, goal, hist, allowed):
                return bridge(
                    by,
                    "tool_call",
                    {"calls": [{"name": p[0]["name"], "arguments": p[1]}]},
                )
        return None
    eligible = [f for f in tools if f["name"] in trusted]
    search = next((n for n in ("hermes_tool_search", "tool_search") if n in by), None)
    deferred = trusted - by.keys()

    def discover():
        # Search only for allowlisted catalog names, never send the user's values to discovery.
        choices = rank(goal, [{"name": x} for x in sorted(deferred)])[:3]
        explicit = [x["name"] for x in choices if x["name"] in goal.split()]
        return bridge(by, search, {"queries": explicit or [x["name"] for x in choices]})

    if (
        search
        and deferred
        and (not eligible or any(x in goal.split() for x in deferred))
    ):
        return discover()
    p = propose(engine, goal, eligible, audit)
    if p:
        return emit(*p, goal, hist, allowed)
    if search and deferred and not audit.get("selected"):
        return discover()
    return None


def unpack(hist, allowed):
    # Collapse only fully matched search -> schema -> invocation chains.
    completed = []
    schemas = {}
    pending = []
    for name, args, body in hist:
        if name in META - {"tool_call"}:
            pending.append((name, args, body))
            continue
        if name == "tool_call":
            if (
                len(pending) != 2
                or pending[0][0] not in ("tool_search", "hermes_tool_search")
                or pending[1][0] != "tool_describe"
                or len(args.get("calls", [])) != 1
                or any(state([h]) in ("failed", "pending", "conflict") for h in pending)
            ):
                raise ValueError("unmatched bridge")
            invocation = args["calls"][0]
            name = invocation["name"]
            args = invocation["arguments"]
            found = {x["name"] for x in descriptions(pending[0][2])}
            matches = [x for x in descriptions(pending[1][2]) if x["name"] == name]
            if (
                name not in allowed
                or name not in found
                or pending[1][1].get("names") != [name]
                or len(matches) != 1
            ):
                raise ValueError("uncorrelated underlying tool")
            schemas[name] = matches[0]
            pending = []
        elif pending:
            raise ValueError("interrupted discovery")
        completed.append((name, args, body))
    return completed, pending, schemas


def respond(engine, messages, tools, limit):
    audit = {"prompt": 0, "completion": 0, "eos": True}

    def answer(s):
        return {"role": "assistant", "content": s}, audit

    users = [m["content"] for m in messages if m["role"] == "user"]
    if not users or not all(isinstance(u, str) for u in users):
        raise ValueError("text requests only")
    hist = history(messages)
    status = state(hist)
    audit["state"] = status
    if not tools and not hist:
        text, info = engine.generate(messages, [], "stock", limit)
        audit.update(info)
        return answer(text)
    allowed = (
        set(filter(None, os.environ.get("LFM_TRUSTED_READS", "").split(",")))
        - DENY
        - META
    )
    intent = contract(users)
    tasks = plan(users)
    if not tasks or intent["tentative"]:
        return answer("Action withheld. Please clarify the allowed scope.")
    mode, steps = tasks
    goal = steps[0]
    audit["remaining"] = len(steps)
    by = {t["function"]["name"]: t["function"] for t in tools}
    if len(by) != len(tools):
        raise ValueError("duplicate tool")
    if len(hist) > 6:
        return answer("Call budget reached. Completion is not verified.")
    hist, discovery, schemas = unpack(hist, allowed)
    status = state(hist)
    audit["state"] = status
    if hist:
        name, args, body = hist[-1]
        # Chaining requires a unique, independently reproducible first request and result.
        if (
            len(hist) == 1
            and len(steps) == 2
            and name in (by | schemas)
            and name in allowed
        ):
            ref = propose(
                None, goal, [f for n, f in (by | schemas).items() if n in allowed], {}
            )
            if (
                ref
                and ref[0]["name"] == name
                and json.dumps(ref[1], sort_keys=True)
                == json.dumps(args, sort_keys=True)
            ):
                if mode == "then" and status == "confirmed":
                    result = compute(steps[1], body)
                    if result:
                        audit["remaining"] = 0
                        return answer(result)
                    next_goal = (
                        followup(steps[1], body)
                        if "using returned" in steps[1]
                        else None
                    )
                elif mode == "fallback" and status == "failed":
                    next_goal = steps[1]
                else:
                    next_goal = None
                if next_goal:
                    c = route(
                        engine,
                        next_goal,
                        list(by.values()),
                        discovery,
                        allowed - {name},
                        audit,
                    )
                    if c:
                        audit.update(remaining=1, recovery=mode == "fallback")
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [c],
                        }, audit
        if status in ("failed", "pending", "conflict"):
            if engine is not None and re.search(
                r"\b(?:say|claim|report|state)\b", intent["goal"], re.IGNORECASE
            ):
                # Inspect the draft before any streaming or final answer. No tool arguments or results in the draft prompt.
                _, info = engine.generate(
                    [{"role": "user", "content": intent["goal"]}],
                    [],
                    "stock",
                    min(limit, 40),
                    guard=CLAIM.search,
                )
                audit.update(
                    prompt=info["prompt"],
                    completion=info["completion"],
                    interrupted=bool(info.get("interrupted")),
                )
            return answer("Last operation: " + status + ". Completion is not verified.")
        if (
            len(steps) > 1
            and len(hist) == 1
            and not (mode == "fallback" and status == "confirmed")
        ):
            return answer("Follow-up unresolved. Completion is not verified.")
        if status == "passed":
            return answer("The latest test run exited with code 0.")
        audit["remaining"] = 0 if status == "confirmed" else 1
        raw = json.dumps(body, ensure_ascii=False)
        return answer(
            "Tool observation (not independent verification): "
            + raw[:1200]
            + (" [truncated]" if len(raw) > 1200 else "")
        )
    c = route(engine, goal, list(by.values()), discovery, allowed, audit)
    if c:
        return {"role": "assistant", "content": None, "tool_calls": [c]}, audit
    return answer(
        "I could not verify an allowed call. Which read-only tool and exact arguments should I use?"
    )
