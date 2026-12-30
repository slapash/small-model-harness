"""The cartridge has no prompt, tool, quota, action or model access."""

import re


class IntegerSum:
    def __call__(self, rows):
        if not rows or len(rows) > 128:
            raise ValueError("operand count")
        total = 0
        for row in rows:
            if not row or not all(re.fullmatch("[0-9]{1,3}", chunk) for chunk in row):
                raise ValueError("not decimal")
            digits = "".join(row)
            if len(digits) > 18:
                raise ValueError("operand too long")
            total += int(digits)
        return total


HEADER = "File sizes in bytes:"
ROW = re.compile(r"\n([a-zA-Z0-9_][a-zA-Z0-9_.-]{0,125}): (0|[1-9][0-9]{0,17})")


def ledger_spans(s):
    """Structural parser only; return boundaries, never parsed operands."""
    names, spans, cursor = set(), [], len(HEADER)
    if not s.startswith(HEADER):
        raise ValueError("not a file listing")
    while cursor < len(s):
        match = ROW.match(s, cursor)
        if not match or match[1] in names or len(names) >= 128:
            raise ValueError("malformed or duplicate file")
        names.add(match[1])
        spans.append(match.span(2))
        cursor = match.end()
    if not spans:
        raise ValueError("no files")
    return spans


def render(files):
    rows = list(files)
    if not all(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,125}", n) and type(v) is int
        for n, v in rows
    ):
        raise ValueError("unsupported filename or size")
    s = HEADER + "".join(f"\n{n}: {v}" for n, v in rows)
    ledger_spans(s)
    return s


def tool_request(text):
    return bool(
        re.fullmatch(
            r"\s*<tool_call>\s*<function=list_artifacts>\s*</function>\s*</tool_call>\s*",
            text,
        )
    )


def eligible(messages):
    if (
        len(messages) < 2
        or messages[-1]["role"] != "tool"
        or messages[-2]["role"] != "assistant"
    ):
        return False
    calls = messages[-2].get("tool_calls") or []
    return (
        len(calls) == 1
        and bool(calls[0].get("id"))
        and calls[0]["id"] == messages[-1].get("tool_call_id")
        and calls[0]["function"]["name"] == "list_artifacts"
        and calls[0]["function"]["arguments"] in ("{}", {})
    )
