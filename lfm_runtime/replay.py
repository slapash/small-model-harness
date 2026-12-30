"""Audit the saved Hermes turns without importing Hermes, torch or the model."""

import hashlib
import json
import re
from pathlib import Path

from .audit import DEV, SCHEMA, SYSTEM, prompt
from .cartridge import eligible, render, tool_request

HERE = Path(__file__).resolve().parent
ARMS = ("visible", "stock", "sum", "native", "wrong", "blank")
REV = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"


def parse(text, quota=False):
    """Accept just the requested manifest, never evaluate an expression."""

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate field")
        return dict(pairs)

    if len(text.splitlines()) != 1:
        return None
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None
    if (
        isinstance(obj, dict)
        and set(obj) == ({"bytes", "files", "action"} if quota else {"bytes", "files"})
        and all(type(obj[k]) is int for k in ("bytes", "files"))
        and (not quota or obj["action"] in ("SHIP", "SPLIT"))
    ):
        return obj
    return None


def check(r, arm, files, cap=None, strict=False):
    assert r["calls"][1]["raw"].strip() == r["final"]
    return check_trace(r, arm, files, cap, strict)


def check_trace(r, arm, files, cap=None, strict=False):
    assert r["completed"] is True and r["error"] is None
    assert r["tool_calls"] == 1 and r["api_calls"] == 2
    check_turns(r, arm, files, cap, strict, "stop")
    return parse(r["calls"][1]["raw"].strip(), cap is not None)


def check_repeat(r, arm, files, cap, strict):
    """Prove a second tool call, not an inference error or a legitimate answer."""
    assert (
        r["completed"] is False
        and r["error"] == "HTTP 400: trial request budget exhausted"
    )
    assert r["tool_calls"] == 1 and r["api_calls"] == 3
    assert (
        r["final"].endswith(r["error"]) and parse(r["final"], cap is not None) is None
    )
    check_turns(r, arm, files, cap, strict, "tool_calls")
    first, second = r["calls"]
    assert tool_request(second["raw"]) and first["raw"] == second["raw"]
    assert first["generated"] == second["generated"]


def check_turns(r, arm, files, cap, strict, finish):
    listing = render(sorted(files.items()))
    assert r["arm"] == arm and r["task"] == ("manifest" if cap is None else "quota")
    assert r["tool_outputs"] == [listing]
    identity = r["identity"]
    assert identity["revision"] == REV
    assert (
        identity["sha256"] + "  model.safetensors"
        in (HERE / "snapshot.sha256").read_text().splitlines()
    )
    assert identity["params"] == 1_728_801_536 and identity["trainable"] == 0
    assert identity["dtype"] == "torch.bfloat16" and identity["attention"] == "sdpa"
    assert (
        identity["greedy"] and not identity["thinking"] and identity["device"] == "cpu"
    )
    p = identity["preflight"]
    assert p["tap"] == p["zero"] == p["identity"] == p["removed"] == 0 < p["active"]

    first, second = r["calls"]
    assert first["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt(cap, strict)},
    ]
    assert tool_request(first["raw"]) and eligible(second["messages"])
    assert second["messages"] == first["messages"] + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_artifacts", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": listing},
    ]
    for i, call in enumerate((first, second)):
        assert call["arm"] == arm and call["index"] == i
        assert call["tools"] == [{"type": "function", "function": SCHEMA}]
        request = json.dumps(
            [call["messages"], call["tools"]], sort_keys=True, separators=(",", ":")
        )
        assert call["request"] == hashlib.sha256(request.encode()).hexdigest()
        assert call["limit"] == 1024 and call["eos"] is True
        assert call["finish"] == ("tool_calls", finish)[i]
        for field in ("raw_ids", "recipient", "generated"):
            assert re.fullmatch("[0-9a-f]{64}", call[field])
        active = i == 1 and arm in (
            "sum",
            "native",
            "wrong",
            "ledger",
            "ledger-native",
            "ledger-wrong",
        )
        assert call["write"] is active
        if active:
            assert call["delta_max"] > 0
        else:
            assert call.get("delta_max", 0) == 0
        if i == 0 or arm == "stock":
            assert call["raw_ids"] == call["recipient"] and "slots" not in call
        else:
            assert call["raw_ids"] != call["recipient"] and call["site"] == 0
            assert call["operands"] == len(files) and call["slots"] > 0


def without_largest(files):
    total = sum(files.values())
    drop = next(
        name
        for name in sorted(files, key=lambda k: (-files[k], k))
        if len(str(total - files[name])) == len(str(total))
    )
    return {k: v for k, v in files.items() if k != drop}, drop


def grade(name, files, arms, swapped=None, exclude=None):
    records = {
        arm: json.loads((HERE / "evidence" / f"{name}-{arm}.json").read_text())
        for arm in arms
    }
    answers = {a: check(r, a, files) for a, r in records.items()}
    ref = records["visible"]
    for r in records.values():
        assert r["exclude"] == exclude and r["identity"] == ref["identity"]
        for call, original in zip(r["calls"], ref["calls"]):
            assert (
                call["request"] == original["request"]
                and call["raw_ids"] == original["raw_ids"]
            )
        assert r["calls"][0]["generated"] == ref["calls"][0]["generated"]
    expected = {"files": len(files), "bytes": sum(files.values())}
    if len(arms) == 1:
        assert answers["visible"] != expected
        print(name, expected, "STOP: visible returned", answers["visible"])
        return "blocked"
    assert answers["visible"] == answers["sum"] == expected
    if arms == ("visible", "sum"):
        print(name, expected, "development visible and sum correct")
        return "development"
    assert arms == ARMS
    recipients = {a: r["calls"][1]["recipient"] for a, r in records.items()}
    assert len({recipients[a] for a in ("sum", "native", "blank", "wrong")}) == 1
    assert len(set(recipients.values())) == 3
    assert swapped is not None and swapped != expected["bytes"]
    assert answers["wrong"] == {**expected, "bytes": swapped}
    assert answers["native"] == expected
    stock = answers["stock"]
    controlled = answers["blank"] != expected
    functional = stock != expected and controlled
    numeric = functional and stock is not None and stock["bytes"] != expected["bytes"]
    print(
        name,
        expected,
        "stock:",
        stock if stock is not None else "invalid JSON",
        "functional win:",
        functional,
        "strict numeric win:",
        numeric,
    )
    if numeric:
        return "numeric"
    if functional and stock is None:
        return "invalid-stock"
    assert stock == answers["blank"] == expected
    return "tie"


def main():
    if not __debug__:
        raise SystemExit("replay requires assertions")
    full = {
        p.name: p.stat().st_size
        for p in (HERE.parent / "internals/weights").glob("*.safetensors")
    }
    fixture = {k + ".safetensors": v for k, v in DEV.items()}
    transfer = json.loads((HERE / "transfer.json").read_text())
    assert set(transfer) == {"kv", "post", "tail"}
    for inventory in [full, *transfer.values()]:
        assert not set(fixture).intersection(inventory)
        assert not set(fixture.values()).intersection(inventory.values())
    subset, dev_drop = without_largest(fixture)
    reduced, drop = without_largest(full)
    assert grade("fixture", fixture, ARMS, sum(subset.values())) == "numeric"
    assert (
        grade("subset", subset, ("visible", "sum"), exclude=dev_drop) == "development"
    )
    assert grade("full", full, ARMS, sum(reduced.values())) == "invalid-stock"
    assert grade("reduced", reduced, ARMS, sum(full.values()), drop) == "invalid-stock"
    outcomes = {}
    for name, files in transfer.items():
        donor, _ = without_largest(files)
        arms = ARMS if name == "kv" else ("visible",)
        outcomes[name] = grade(name, files, arms, sum(donor.values()))
        assert {p.stem for p in (HERE / "evidence").glob(f"{name}-*.json")} == {
            f"{name}-{a}" for a in arms
        }
    assert outcomes == {"kv": "tie", "post": "blocked", "tail": "blocked"}
    print("Archived results reproduced. Strict numeric gates: R2 FAIL, R3 FAIL.")


if __name__ == "__main__":
    main()
