"""Private fixture preparation. Use AST and JSON, not imported benchmark code."""

import ast
import json
import re

from . import field as F

RAW = "https://raw.githubusercontent.com/"
EXTRA = {
    "ifeval": (
        RAW
        + "google-research/google-research/master/instruction_following_eval/data/input_data.jsonl",
        "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    ),
    "if-rules": (
        RAW
        + "google-research/google-research/master/instruction_following_eval/instructions.py",
        "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    ),
    "tau-db": (
        RAW + "sierra-research/tau2-bench/main/data/tau2/domains/retail/db.json",
        "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    ),
    "tau-tasks": (
        RAW + "sierra-research/tau2-bench/main/data/tau2/domains/retail/tasks.json",
        "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    ),
    "tau-tools": (
        RAW + "sierra-research/tau2-bench/main/src/tau2/domains/retail/tools.py",
        "d0a9afdd44dbb1e7b1b4d19e0acf8ba9e3c99db78f775383a4b63fe5b0ccf52a",
    ),
}
TAGS = [
    "startend:quotation",
    "punctuation:no_comma",
    "detectable_format:title",
    "detectable_format:json_format",
]


def strict(tag, text, eos):
    v = text.strip()
    if not v or not eos:
        return False
    if tag == TAGS[0]:
        return len(v) > 1 and v[0] == v[-1] == '"'
    if tag == TAGS[1]:
        return "," not in v
    if tag == TAGS[2]:
        return any(
            x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", v)
        )
    assert tag == TAGS[3]
    for start in ["```json", "```Json", "```JSON", "```"]:
        v = v.removeprefix(start)
    try:
        json.loads(v.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def chats():
    F.data("if-rules", EXTRA)
    rows = [json.loads(s) for s in F.data("ifeval", EXTRA).splitlines()]
    out = []
    for tag in TAGS:
        cohort = sorted(
            [r for r in rows if r["instruction_id_list"] == [tag]],
            key=lambda r: F.order(r["key"]),
        )
        for r in cohort[:3]:
            out.append(
                (
                    "ifeval",
                    "if:" + str(r["key"]),
                    [{"role": "user", "content": r["prompt"]}],
                    tag,
                )
            )
    for record in json.loads(F.data("multi"))["rows"]:
        r = record["row"]
        i = record["row_idx"]
        if r["axis"] != "INSTRUCTION_RETENTION" or i in (2, 3, 4):
            continue
        assert not record["truncated_cells"]
        c = r["conversation"]
        messages = [
            {"role": x.lower(), "content": y}
            for x, y in zip(c["role"], c["content"], strict=True)
        ]
        assert messages[0]["role"] == messages[-1]["role"] == "user"
        out.append(
            (
                "multi",
                "mc:" + str(i),
                messages,
                [r["target_question"], r["pass_criteria"]],
            )
        )
    assert len(out) == 15
    return out


def tool(name, desc, **properties):
    props = {k: {"type": v.rstrip("?")} for k, v in properties.items()}
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": [k for k, v in properties.items() if not v.endswith("?")],
        },
    }


def sandbox():
    # Schema menus adapted to the public milestones, not the single-name pilot.
    fs = [
        tool(
            "search_holiday",
            "Find the timestamp of a holiday.",
            holiday_name="string",
            year="integer?",
        ),
        tool(
            "search_lat_lon",
            "Look up address by latitude and longitude.",
            latitude="number",
            longitude="number",
        ),
        tool(
            "search_location_around_lat_lon",
            "Search by location name to get address and phone number.",
            location="string",
            latitude="number?",
            longitude="number?",
        ),
        tool(
            "search_weather_around_lat_lon",
            "Get weather including temperature. Use days 0 for today.",
            days="integer",
            latitude="number?",
            longitude="number?",
        ),
        tool("search_stock", "Find a stock symbol by company name.", query="string"),
        tool(
            "convert_currency",
            "Convert an amount between currencies using ISO codes.",
            amount="number",
            from_currency_code="string",
            to_currency_code="string",
        ),
    ]
    for x in ast.walk(ast.parse(F.data("apple"))):
        if (
            not isinstance(x, ast.Call)
            or getattr(x.func, "id", None) != "ScenarioExtension"
            or x.lineno < 722
        ):
            continue
        kw = {k.arg: k.value for k in x.keywords}
        msg = kw["messages"].elts[-1]
        g = ast.literal_eval(msg.values[[k.value for k in msg.keys].index("content")])
        [trace] = [
            ast.literal_eval(n)
            for n in ast.walk(x)
            if isinstance(n, ast.Dict)
            and [getattr(k, "value", None) for k in n.keys]
            == ["tool_name", "arguments"]
        ]
        name = trace["tool_name"]
        assert ast.literal_eval(kw["tool_allow_list"]) == [name]
        yield (
            "apple",
            f"apple:{x.lineno}",
            g,
            fs,
            {
                name: {
                    k: [v] if v is not None else [None, ""]
                    for k, v in trace["arguments"].items()
                }
            },
        )


# Authenticated fixtures. No gold call or reason is inserted into a request.
CUSTOMERS = {
    "76": "ava_nguyen_6646",
    "81": "james_kim_7213",
    "88": "daiki_silva_2903",
    "90": "emma_kovacs_9839",
    "113": "yara_muller_8652",
}


def retail():
    F.data("tau-tools", EXTRA)
    db = json.loads(F.data("tau-db", EXTRA))
    fs = [
        tool(
            "get_order_details",
            "Get current status and order details.",
            order_id="string",
        ),
        tool(
            "cancel_pending_order",
            "Cancel an approved pending order and refund it. Reasons: no longer needed or ordered by mistake.",
            order_id="string",
            reason="string",
        ),
        tool(
            "transfer_to_human_agents",
            "Escalate an unresolved request.",
            summary="string",
        ),
    ]
    for t in json.loads(F.data("tau-tasks", EXTRA)):
        key = t["id"]
        if key not in CUSTOMERS:
            continue
        assert not t["initial_state"]
        actions = t["evaluation_criteria"]["actions"]
        assert all(a["name"] == "cancel_pending_order" for a in actions)
        targets = {a["arguments"]["order_id"]: a["arguments"] for a in actions}
        orders = {
            i: o
            for i, o in db["orders"].items()
            if o["user_id"] == CUSTOMERS[key] and o["status"] == "pending"
        }
        assert targets.keys() <= orders.keys() and len(targets) == len(actions)
        msg = t["user_scenario"]["instructions"]
        for oid, o in orders.items():
            g = (
                "Authenticated customer. Requested edits, partial cancellation and replacements are unavailable. Customer has confirmed the applicable cancellations and refunds. "
                + msg["reason_for_call"]
                + " "
                + msg["task_instructions"]
                + "\nConsider ONLY pending order "
                + oid
                + " containing "
                + ", ".join(item["name"] for item in o["items"])
                + ". Cancel it only if it matches the request, otherwise do not call any tool."
            )
            target = (
                {"cancel_pending_order": {k: [v] for k, v in targets[oid].items()}}
                if oid in targets
                else None
            )
            yield "tau", f"tau:{key}:{oid}", g, fs, target


def actions():
    return [*sandbox(), *retail()]


def success(k, t, got):
    return F.bench.meets("irrelevant" if t is None else k, t, got)


def effects(rows, answers):
    # Apply only to a private in-memory projection, including amounts and gift card credits.
    db = json.loads(F.data("tau-db", EXTRA))

    def final(uid, calls):
        orders = {
            i: o
            for i, o in db["orders"].items()
            if o["user_id"] == uid and o["status"] == "pending"
        }
        changes = {}
        credits = {}
        for call in calls:
            if call is None:
                continue
            if (
                not call
                or call[0] != "cancel_pending_order"
                or set(call[1]) != {"order_id", "reason"}
            ):
                return False
            i = call[1]["order_id"]
            r = call[1]["reason"]
            if (
                not isinstance(i, str)
                or i not in orders
                or i in changes
                or r not in ("no longer needed", "ordered by mistake")
            ):
                return False
            refunds = []
            for p in orders[i]["payment_history"]:
                pid = p["payment_method_id"]
                refunds.append(("refund", pid, p["amount"]))
                if pid.startswith("gift_card"):
                    credits[pid] = round(credits.get(pid, 0) + p["amount"], 2)
            changes[i] = ("cancelled", r, refunds)
        return changes, credits

    passed = []
    for key, uid in CUSTOMERS.items():
        sub = [r for r in rows if r[1].startswith("tau:" + key + ":")]
        assert sub
        gold = final(uid, [F.witness(r[4]) for r in sub])
        assert gold and gold[0]
        if final(uid, [answers[r[1]] for r in sub]) == gold:
            passed.append(key)
    return passed
