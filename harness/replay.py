"""Replay published decisions and compare stored grades. No inference or SQL execution."""

import json
from collections import Counter, defaultdict
from pathlib import Path


def load(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))


def review(rows):
    groups = defaultdict(list)
    caught = false_alarms = abstained = 0
    for row in rows:
        if not isinstance(row["bad"], bool):
            raise TypeError("expected a boolean SQL label")
        a, b = row["votes"]
        if {a, b} - {"accept", "flag"}:
            raise ValueError("unexpected choice")
        vote = a if a == b else "abstain"
        bad = row["bad"]
        caught += vote == "flag" and bad
        false_alarms += vote == "flag" and not bad
        abstained += vote == "abstain"
        correct = vote == ("flag" if bad else "accept")
        groups[row["key"]].append((row, correct))
    if len(groups) != 12 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("expected twelve four-way contrasts")
    for group in groups.values():
        if len({(r["task"], r["query"]) for r, _ in group}) != 4:
            raise ValueError("duplicate requirement/query pair")
        for field in ("task", "query"):
            labels = {(r[field], r["bad"]) for r, _ in group}
            if len(labels) != 4 or len({key for key, _ in labels}) != 2:
                raise ValueError(
                    "each requirement and query must occur under both labels"
                )
    complete = sorted(k for k, g in groups.items() if all(ok for _, ok in g))
    return {
        "caught": caught,
        "false_alarms": false_alarms,
        "abstained": abstained,
        "complete": len(complete),
        "fully_correct": complete,
        "screen": "PASS" if caught >= 16 and not false_alarms else "FAIL",
    }


def routes(rows, policy):
    plans = defaultdict(list)
    for row in rows:
        if row[policy] not in {"abstain", "conflict", "support"}:
            raise ValueError("unknown route decision")
        plans[row["key"]].append(row["plan"])
    # Each active request has three proposals; controls have one each.
    observed = Counter(
        (key.split("-")[0], tuple(sorted(p))) for key, p in plans.items()
    )
    expected = {}
    for language in ("en", "fr"):
        expected[language, ("invented", "route", "swap")] = 10
        expected[language, ("inactive",)] = 1
        expected[language, ("missing",)] = 1
    if observed != expected:
        raise ValueError("unexpected route or control coverage")

    def count(plan, decision):
        return sum(r["plan"] == plan and r[policy] == decision for r in rows)

    return {
        "support": count("route", "support"),
        "swap": count("swap", "conflict"),
        "invented": count("invented", "conflict"),
        "false_support": count("swap", "support") + count("invented", "support"),
        "missing_abstained": count("missing", "abstain"),
        "inactive_supported": count("inactive", "support"),
    }


def clients(data):
    cases = data["cases"]
    arms = {"plain", "check", "retry", "assisted", "routed", "hermes"}
    if len(cases) != 6 or len({c["id"] for c in cases}) != 6:
        raise ValueError("expected six distinct client tasks")
    if any(set(c["results"]) != arms for c in cases):
        raise ValueError("expected all six policies for every task")
    results = [r for case in cases for r in case["results"].values()]
    if any(not isinstance(r[k], bool) for r in results for k in ("ok", "public_pass")):
        raise ValueError("expected boolean client grades")
    schedules = {c["id"] for c in cases if c["id"].startswith("schedule-")}
    solver = data["solver"]
    if (
        len(schedules) != 3
        or len(solver) != 3
        or {s["id"] for s in solver} != schedules
    ):
        raise ValueError("expected one solver result for each schedule")
    if any(not isinstance(s["independent_pass"], bool) for s in solver):
        raise ValueError("expected boolean solver grades")
    solved = {
        arm: {c["id"] for c in cases if c["results"][arm]["ok"]}
        for arm in cases[0]["results"]
    }
    comparisons = {}
    for baseline in ("plain", "retry", "check"):
        comparisons[baseline] = {
            "fixes": sorted(solved["assisted"] - solved[baseline]),
            "harms": sorted(solved[baseline] - solved["assisted"]),
        }
    win = all(
        comparisons[b]["fixes"] and not comparisons[b]["harms"]
        for b in ("plain", "retry")
    )
    return {
        "solved": {k: len(v) for k, v in solved.items()},
        "common_misses": sorted({c["id"] for c in cases} - set.union(*solved.values())),
        "assisted_vs": comparisons,
        "assistance": "PASS" if win else "FAIL",
        "public_passed_all": all(r["public_pass"] for r in results),
        "any_cutoff": any(r["cutoffs"] for r in results),
        "solver_passes": sum(r["independent_pass"] for r in solver),
        "solver_calls": sum(len(r["calls"]) for r in solver),
        "solver_seconds": round(sum(r["seconds"] for r in solver), 4),
    }


if __name__ == "__main__":
    records = load("routes.json")
    print(
        json.dumps(
            {
                "clients": clients(load("clients.json")),
                "d1": review(load("review.json")["transfer"]),
                "routes": {p: routes(records, p) for p in ("rule", "hybrid")},
            },
            indent=2,
        )
    )
