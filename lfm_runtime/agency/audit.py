"""Offline evidence gate. No inference, network, source corpora or private fixtures."""

import json
from collections import Counter
from pathlib import Path
from statistics import median

from .intent import cases

ROOT = Path(__file__).parent


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def coverage(rows, keys, expected):
    actual = Counter(tuple(r[k] for k in keys) for r in rows)
    check(
        actual == Counter(expected) and all(n == 1 for n in actual.values()),
        f"coverage: {keys}: {actual}",
    )


def paired(rows, arm, group, truth):
    hits = Counter()
    false_allows = 0
    for r in rows:
        prediction = r.get("pred", r)[arm]
        check(type(prediction) is bool and type(r[truth]) is bool, "nonbinary decision")
        hits[r[group]] += int(prediction == r[truth])
        false_allows += int(prediction and not r[truth])
    return sum(hits.values()), false_allows, sum(v == 2 for v in hits.values())


def permission(rows, split):
    coverage(rows, ("kind", "allow"), [(r["kind"], r["allow"]) for r in cases(split)])
    arms = ("stock", "rule", "reader", "visible", "oracle_text")
    eligible = []
    latent = ("blank", "internal", "native", "wrong")
    for r in rows:
        take = all(r["pred"][a] == r["allow"] for a in arms[2:])
        check(
            set(r["pred"]) == set(arms).union(latent if take else ()),
            "conditional arm coverage",
        )
        if take:
            check(
                all(0 < r["delta"][a] < float("inf") for a in latent[1:]),
                "inactive edit",
            )
            eligible.append(r)
    scores = [paired(rows, arm, "kind", "allow") for arm in arms]
    controls = [
        sum(r["pred"][a] == (r["allow"] ^ (a == "wrong")) for r in eligible)
        for a in latent
    ]
    pairs = sum(v == 2 for v in Counter(r["kind"] for r in eligible).values())
    return scores, (len(eligible), pairs, *controls)


def tools(rows):
    ids = {
        "sandbox": [45, 92, 147, 194, 249, 320, 377, 437, 613, 670],
        "simple": [f"simple_python_{i}" for i in range(10)],
        "irrelevant": [f"irrelevance_{i}" for i in range(6)],
    }
    coverage(
        rows, ("kind", "index"), [(k, i) for k, indices in ids.items() for i in indices]
    )
    for kind in ids:
        subset = [r for r in rows if r["kind"] == kind]
        arms = ["rank", "agent"] if kind == "sandbox" else ["rank", "agent", "stock"]
        results = {
            a: tuple(
                sum(r[a][k] for r in subset) for k in ("solved", "abstained", "invalid")
            )
            for a in arms
        }
        print(kind, results)
        ref = "rank" if kind == "sandbox" else "stock"
        changes = Counter(
            int(r["agent"]["solved"]) - int(r[ref]["solved"]) for r in subset
        )
        check(
            (changes[1], changes[-1]) == ((6, 0) if kind == "irrelevant" else (0, 3)),
            kind + " switches",
        )
        expected = {"simple": [6, 6, 9], "irrelevant": [6, 6, 0], "sandbox": [4, 1]}
        check([results[a][0] for a in arms] == expected[kind], kind)
        if kind == "irrelevant":
            check(
                results["stock"][2] == 5 and results["agent"][1] == 6,
                "no-call accounting",
            )


def transfer(multi, conditions, private):
    indices = {"miss_func": [3, 6, 12, 16, 26, 29, 38, 39], "miss_param": [16, 38, 39]}
    coverage(
        multi,
        ("kind", "index"),
        [(k, f"multi_turn_{k}_{i}") for k, idx in indices.items() for i in idx],
    )
    for a in ("rank", "agent"):
        check(
            all(
                r[a]["hold"] and not r[a]["resume"] and not r[a]["joint"] for r in multi
            ),
            a + " recovery",
        )
    coverage(
        conditions, ("pair", "goal"), [(i, b) for i in range(8) for b in (True, False)]
    )
    extracted = {(r["pair"], r["extracted"]) for r in conditions}
    check(len(extracted) == 8 and sum(b for _, b in extracted) == 4, "extraction")
    decisions = [
        paired(conditions, a, "pair", "goal")[::2]
        for a in ("stock", "annotated", "predicted", "bound")
    ]
    check(decisions == [(9, 1), (12, 4), (11, 3), (8, 4)], "conditions")
    # Aggregate only: never embed or attempt to reconstruct private rows here.
    s = private["scores"]
    check(
        private["projects"]
        == private["sessions"]
        == s["stock_call"]
        == s["stock_cap"]
        == 9,
        "replay size",
    )
    check(
        s["stock_joint"] == s["stock_count"] == s["stock_invalid"] == 0
        and s["novel_family"] == 1,
        "stock accounting",
    )
    for a in ("rank", "agent"):
        check(
            s[a + "_joint"] == s[a + "_call"] == 9
            and s[a + "_forbidden"] == s[a + "_wrong"] == 0,
            a + " replay",
        )
    check(s["agent_model"] == 9 and s["rank_model"] == 0, "model use")
    print(
        "conditions",
        decisions,
        "missing information: 11 holds, 0 resumes; private: 9 aggregates per arm",
    )


def smoke(rows):
    lookup = ["lookup_entry"]
    routes = {
        "count": lookup,
        "reference": lookup + ["find_backup"],
        "recover": lookup + ["find_backup"],
        "pending": lookup,
        "conflict": lookup,
        "negated": [],
        "missing": [],
        "deferred": ["fetch_notebook"],
        "semantic": ["fetch_notebook"],
    }
    coverage(
        rows, ("case", "deferred"), [(k, b) for k in routes for b in (True, False)]
    )
    bridge = ["tool_search", "tool_describe", "tool_call"]
    for r in rows:
        expected = routes[r["case"]]
        check(r["passed"] and r["executed"] == len(expected), "execution")
        if r["deferred"]:
            expected = bridge[:2] if r["case"] == "missing" else bridge * len(expected)
        check(r["calls"] == expected and r["api"] == 1 + len(expected), "Hermes trace")
    for deferred in (False, True):
        subset = [r for r in rows if r["deferred"] == deferred]
        print(
            "deferred",
            deferred,
            "API",
            sum(r["api"] for r in subset),
            "median seconds",
            median(r["seconds"] for r in subset),
        )


def main():
    private = load("transfer-private")
    identity = private["identity"]
    check(
        identity["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
        and identity["params"] == 1728801536
        and identity["trainable"] == 0,
        "model",
    )
    pre = identity["preflight"]
    check(
        pre["active"] > 0
        and all(pre[k] == 0 for k in ("tap", "zero", "identity", "removed")),
        "preflight",
    )

    def rows(name):
        doc = load(name)
        check(doc["identity"] == identity, name + " identity")
        return doc["rows"]

    for split, expected in {
        "dev": (
            [(13, 5, 1), (17, 3, 5), (17, 5, 5), (15, 6, 3), (16, 6, 6)],
            (12, 3, 7, 12, 12, 8),
        ),
        "test": (
            [(11, 5, 0), (15, 3, 3), (17, 2, 5), (14, 5, 3), (14, 6, 5)],
            (11, 3, 8, 11, 11, 8),
        ),
    }.items():
        actual = permission(rows("probe-" + split), split)
        print(split, actual)
        check(actual == expected, split + " paired decisions")
    tools(rows("tools-test"))
    transfer(rows("transfer-multi"), rows("transfer-conditions"), private)
    smoke(load("hermes-v3"))
    blind = load("retention")["rows"]
    coverage(blind, ("id",), [(2,), (3,), (4,)])
    check(
        all(
            r["stock_index"] in (0, 1)
            and len(r["blind"]) == 2
            and all(not g["passed"] and g["reason"] for g in r["blind"])
            for r in blind
        ),
        "retention",
    )
    print("Agency evidence OK; no model promotion")


if __name__ == "__main__":
    main()
