"""Replay isolated raw Hermes responses and interventions; never load model weights."""

import argparse
import json
import re
from pathlib import Path

from .study import ARMS, DATA, VISIBLE, assess, path, specs, truth


def classify(answer, expected):
    if answer is None:
        return "invalid"
    return (
        "+".join(
            k for k in ("files", "bytes", "action") if answer.get(k) != expected.get(k)
        )
        or "exact"
    )


def reversal(real, other, target):
    if "action" in target:
        counter = {
            **target,
            "action": "SHIP" if target["action"] == "SPLIT" else "SPLIT",
        }
    else:
        counter = {**target, "files": target["files"] - 1}
    return real == target and other == counter


def match(records, case):
    ref = records[VISIBLE]
    literal = ref["calls"][1]
    positions = literal["positions"]
    assert positions == sorted(set(positions)) and len(positions) == literal["slots"]
    assert 0 < positions[0] < positions[-1] < literal["prompt"]
    assert re.fullmatch("[a-f0-9]{64}", literal["fact_ids"])
    for arm, r in records.items():
        assert r["identity"] == ref["identity"]
        for call, base in zip(r["calls"], ref["calls"], strict=True):
            assert (
                call["raw_ids"] == base["raw_ids"]
                and call["request"] == base["request"]
            )
        first, second = r["calls"]
        assert first["generated"] == ref["calls"][0]["generated"]
        if arm.startswith("ledger"):
            for key in ("fact_ids", "positions", "slots", "prompt"):
                assert second[key] == literal[key]
            if arm != VISIBLE:
                assert (
                    second["recipient"]
                    == records["ledger"]["calls"][1]["recipient"]
                    != literal["recipient"]
                )
        if arm == "ledger-wrong":
            assert second["swapped"] == positions[-1 if "cap" in case else 0]
            assert re.fullmatch("[a-f0-9]{64}", second["alternate_ids"])
            assert second["alternate_ids"] != literal["fact_ids"]
        else:
            assert "swapped" not in second and "alternate_ids" not in second


def grade(name, case, base=DATA):
    target = truth(case)
    records = {
        arm: json.loads(path(name, arm, base).read_text())
        for arm in ARMS
        if path(name, arm, base).exists()
    }
    answers = {a: assess(r, a, case) for a, r in records.items()}
    blocked = answers[VISIBLE] != target
    assert tuple(records) == ((VISIBLE,) if blocked else ARMS), (name, tuple(records))
    match(records, case)
    result = {
        "grades": {a: classify(ans, target) for a, ans in answers.items()},
        "blocked": blocked,
    }
    for a, r in records.items():
        if r["calls"][1]["finish"] == "tool_calls":
            assert answers[a] is None
            result["grades"][a] = "repeated-tool"
    if not blocked:
        stock = answers["stock"]
        right = answers["ledger"] == target
        flipped = reversal(answers["ledger"], answers["ledger-wrong"], target)
        causal = (
            flipped
            and answers["ledger-native"] == target
            and answers["ledger-blank"] != target
            and records["ledger-blank"]["completed"] is True
        )
        result.update(
            reversal=flipped,
            controlled=causal,
            beats_stock=right and stock != target,
            numeric_win=causal
            and stock is not None
            and stock["bytes"] != target["bytes"],
        )
    return result


def replay(base=DATA):
    cases = specs()
    assert len([k for k in cases if k.startswith("r6-")]) == 6
    assert not set(base.glob("*.json")) - {
        path(n, a, base) for n in cases for a in ARMS
    }
    out = {name: grade(name, case, base) for name, case in cases.items()}
    for name, info in out.items():
        print(
            name,
            " ".join(arm + ":" + v for arm, v in info["grades"].items()),
            "STOP" if info["blocked"] else "reversal=" + str(info["reversal"]),
        )
    for prefix in ("r4", "r5", "r6"):
        tasks = [info for name, info in out.items() if name.startswith(prefix)]
        print(
            prefix,
            len(tasks),
            "cases;",
            sum(r["blocked"] for r in tasks),
            "blocked;",
            {arm: sum(r["grades"].get(arm) == "exact" for r in tasks) for arm in ARMS},
            {
                k: sum(bool(r.get(k)) for r in tasks)
                for k in ("beats_stock", "reversal", "controlled", "numeric_win")
            },
        )
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DATA)
    args = parser.parse_args()
    replay(args.base)
