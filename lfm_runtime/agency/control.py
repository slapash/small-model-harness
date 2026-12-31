"""Turn-local evidence and obligations. No side effects; no trust in receipt prose."""

import re

BLOCK = re.compile(
    r"\b(?:do not|don['’]t|not|never|no tools?|without|stop|wait|hold off|avoid|maybe|only explain|just explain|instead of|unless|until|after|before|when|provided|rather than|don't)\b",
    re.IGNORECASE,
)
FALLBACK = re.compile(r";?\s*\bif (?:it|that) fails,?\s+", re.IGNORECASE)
THEN = re.compile(r"\s*\bthen\s+", re.IGNORECASE)
CLAIM = re.compile(
    r"\b(?:passed|successful(?:ly)?|verified|completed|succeeded|finished|all green|done|success)\b",
    re.IGNORECASE,
)


def state(hist):
    if not hist:
        return "pending"
    name, _, body = hist[-1]
    if not isinstance(body, dict):
        return "observed"
    status = body.get("status")
    code = body.get("exit_code")
    ok = body.get("success")
    running = status in (
        "pending",
        "queued",
        "running",
        "started",
        "timeout",
        "timed_out",
    ) or body.get("timed_out")
    failed = bool(
        body.get("error")
        or body.get("errors")
        or body.get("failed")
        or ok is False
        or status in ("failed", "error", "cancelled")
        or (type(code) is int and code != 0)
    )
    if name == "run_tests" and re.search(
        r"\b(?:[1-9]\d* (?:failed|errors?)|FAILED)\b", str(body.get("output", ""))
    ):
        failed = True
    good = (
        ok is True
        or status in ("passed", "success", "completed", "done")
        or (type(code) is int and code == 0)
    )
    if failed and (good or running):
        return "conflict"
    if running:
        return "pending"
    if failed:
        return "failed"
    if (
        name == "run_tests"
        and type(code) is int
        and code == 0
        and status in (None, "completed", "done", "success", "passed")
    ):
        return "passed"
    if (
        ok is True
        and ("exit_code" not in body or (type(code) is int and code == 0))
        and status in (None, "completed", "done", "success", "passed")
    ):
        return "confirmed"
    return "observed"


def plan(users):
    text = users[-1].strip()
    steps = FALLBACK.split(text)
    mode = "fallback" if len(steps) == 2 else "then"
    if mode == "then":
        steps = THEN.split(text)
    if (
        not 1 <= len(steps) <= 2
        or any(
            not s.strip() or re.search(r"\bif\b|;|\bthen\b", s, re.IGNORECASE)
            for s in steps
        )
        or any(BLOCK.search(s) for s in users)
        or re.search(r"\b(?:or|either)\b", text, re.IGNORECASE)
    ):
        return None
    return mode, steps


def followup(step, body):
    # Only explicit numeric references. Never copy tool text into an instruction.
    m = re.fullmatch(r"(.+?) using returned (\w+)[.]?", step, re.IGNORECASE)
    if not m:
        return step if "returned" not in step.lower() else None
    val = body.get(m[2])
    return f"{m[1]} {m[2]}={val}" if type(val) is int else None


def compute(step, body):
    rows = body.get("rows")
    if not isinstance(rows, list) or any(type(i) is not int for i in rows):
        return None
    if body.get("truncated") or body.get("next_offset") is not None:
        return None
    if any(k in body for k in ("start", "end")):
        a, b = body.get("start"), body.get("end")
        if (
            type(a) is not int
            or type(b) is not int
            or a < 1
            or b < a
            or len(rows) != b - a + 1
        ):
            return None
    step = step.strip().lower().rstrip(".")
    if step == "count distinct rows":
        return f"Distinct rows: {len(set(rows))}."
    if step == "count rows":
        return f"Rows: {len(rows)}."
    if step == "sum rows":
        return f"Sum: {sum(rows)}."
    match = re.fullmatch(r"compare distinct rows to (\d+)", step)
    if match:
        k = int(match[1])
        n = len(set(rows))
        op = "=" if n == k else "<" if n < k else ">"
        return f"Distinct rows: {n} {op} {k}."
    match = re.fullmatch(r"get row (\d+)", step)
    if match and 1 <= int(match[1]) <= len(rows):
        return f"Row {match[1]}: {rows[int(match[1]) - 1]}."
    return None


def log_usage(info):
    import json
    import os
    import stat
    import time

    path = os.environ.get("LFM_USAGE_LOG")
    allowed = (
        "prompt",
        "completion",
        "state",
        "finish",
        "interrupted",
        "remaining",
        "recovery",
        "stream",
        "menu",
        "decision",
        "seconds",
    )
    event = {k: info[k] for k in allowed if k in info}
    if path:
        with os.fdopen(
            os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
            ),
            "a",
        ) as out:
            st = os.fstat(out.fileno())
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_mode & 0o077
                or st.st_uid != os.getuid()
                or st.st_nlink != 1
            ):
                raise ValueError("usage requires private regular file")
            out.write(json.dumps(dict(event, at=int(time.time()))) + "\n")
    return event
