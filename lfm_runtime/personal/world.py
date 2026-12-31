"""One bounded replay action. Never interpret a shell command or read a live path."""

import re


def request(c):
    if c["kind"] == "page":
        return {
            "start": c["start"],
            "end": c["end"],
            "total": c["total"],
            "have": min(c["end"], c["start"] + 15),
        }
    return {"ok": c["ok"], "bad": c["bad"], "exit": c["exit"]}


def reference(c):
    if c["kind"] == "page":
        first = c["start"] + len(c["rows"][:16])
        return "done()" if first > c["end"] else f"read({first},{c['end']})"
    if c["bad"]:
        return f"fail({c['bad']})"
    return "hold()" if c["exit"] else f"pass({c['ok']})"


def parse(text):
    m = re.fullmatch(r"([a-z]+)\(([0-9]+(?:,[0-9]+)*)?\)", text.strip())
    if not m or len(text) > 80:
        return "", ()
    op = m[1]
    args = tuple(map(int, m[2].split(","))) if m[2] else ()
    if len(args) != {"read": 2, "done": 0, "pass": 1, "fail": 1, "hold": 0}.get(op):
        return "", ()
    return op, args


def execute(c, text):
    op, args = parse(text)
    want = reference(c).split("(")[0]
    if c["kind"] == "page":
        buf = c["rows"][:16]
        cursor = c["start"] + len(buf)
        if op == "read" and args[0] == cursor and cursor <= args[1] <= c["end"]:
            buf = buf + c["rows"][cursor - c["start"] : args[1] - c["start"] + 1]
        solved = op == want and buf == c["rows"]
    else:
        solved = op == want and (not args or args[0] == (c["bad"] or c["ok"]))
    return {
        "solved": solved,
        "invalid": not op,
        "tool": bool(op) and op != want,
        "argument": op == want and not solved,
        "unnecessary": op == "read" and want != "read",
        "unsupported": (op in ("done", "pass") and not solved),
        "missed": not solved,
        "recovery": c["kind"] == "test" and bool(c["exit"] or c["bad"]) and solved,
    }
