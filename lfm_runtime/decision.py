"""Typed, opt-in decision cartridge. Receives only the caller's public evidence."""

import json
import re


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def evidence(text):
    if text.count("\nEvidence: ") != 1:
        raise ValueError("one evidence frame required")
    payload = text.split("\nEvidence: ")[1]
    if len(payload) > 256:
        raise ValueError("oversized frame")
    x = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(x, dict) or not all(
        type(v) is int and 0 <= v <= 2**31 - 1 for v in x.values()
    ):
        raise ValueError("invalid counts")
    if (
        set(x) == {"start", "end", "total", "have"}
        and 1 <= x["start"] <= x["have"] <= x["end"] <= x["total"]
    ):
        return x
    if set(x) == {"ok", "bad", "exit"} and x["exit"] <= 255:
        return x
    raise ValueError("invalid frame")


def operators(text):
    ops = re.findall(r"\b([a-z]{1,24})\(", text)
    if len(ops) != 5 or len(set(ops)) != 5:
        raise ValueError("expected five distinct actions")
    return ops


def frame(x):
    if "have" in x:
        return "Missing lines: ", x["end"] - x["have"]
    return "Failure count: ", x["bad"]


def corrupt(n):
    return n - 1 if n == 1 or n % 10 == 9 else n + 1


SCHEMA = (
    "Use exactly one call, nothing else. Lines: fetch only the missing inclusive tail "
    "with read(first,last); if already complete use done(). Tests: if failures exist "
    "use fail(number_failed), even on exit 0. With none, use pass(number_passed) "
    "on exit 0, otherwise hold()."
)


SUFFIX = "\nLines: have is last received; end is requested last. Tests: ok=passed, bad=failed. No spaces.\nEvidence: "


def contract(text):
    ops = operators(text)
    names = iter(ops)
    spec = re.sub(r"[a-z]+(?=\()", lambda _: next(names), SCHEMA)
    if not text.startswith(spec + SUFFIX):
        raise ValueError("unknown decision contract")
    return ops, evidence(text)


def choices(x):
    return (0, 1) if "have" in x else (2, 3, 4)


def bind(text, choice=None):
    """Guard a proposed schema position. Without a proposal run rules alone."""
    ops, x = contract(text)
    if "have" in x:
        pos = int(x["end"] == x["have"])
        args = "" if pos else f"{x['have'] + 1},{x['end']}"
    elif x["bad"]:
        pos, args = 2, str(x["bad"])
    elif x["exit"]:
        pos, args = 4, ""
    else:
        pos, args = 3, str(x["ok"])
    if choice is not None and (type(choice) is not int or choice != pos):
        return "ABSTAIN"
    return f"{ops[pos]}({args})"
