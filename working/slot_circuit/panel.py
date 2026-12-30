"""Self-contained stimulus design and causal metrics for the native-slot lookup study."""

from collections import Counter

FRESH = (
    "pencil rabbit violin pepper turtle cloud lemon window "
    "wagon kettle garden anchor button river jacket candle"
).split()
KEY = ["coffee" if k == "kettle" else k for k in FRESH]
ARMS = ("frozen", "text17", "mixed17")
DEPTHS = (0, 2, 6, 10, 14, 18, 22, 23)
TRACE = (3, 6, 9, 10, 11, 12, 13, 14, 15, 18, 22, 23)
ATT = (6, 10, 14, 18, 22)
CODES = {"lookup": [41, 42], "check": [65, 54], "chain": [64, 65]}


def _template():
    out = []
    for keys in (["amber", "basil"], ["basil", "amber"]):
        for values in ([0, 1], [1, 0]):
            for variant, override in enumerate((None, None, 0, 1)):
                for n, key in enumerate(keys):
                    out.append(
                        dict(
                            keys=keys,
                            values=values,
                            key=key,
                            variant=variant,
                            override=override,
                            gold=values[n] if override is None else override,
                        )
                    )
    return out


def trials(op):
    if op not in ("lookup", "check"):
        raise KeyError(op)
    template = _template()
    rows = []
    for x, y in zip(KEY[::2], KEY[1::2]):
        mapping = {"amber": x, "basil": y}
        for base in template:
            row = dict(
                base,
                id=f"{op}:{len(rows)}",
                keys=[mapping[k] for k in base["keys"]],
                key=mapping[base["key"]],
                op=op,
            )
            if op == "check" and row["override"] is None:
                row["gold"] = int(base["gold"] != row["variant"])
            rows.append(row)
    return rows


def chains():
    rows = []
    lookup = trials("lookup")
    for i in range(0, len(lookup), 16):
        for v in (0, 1):
            for first in (0, 1):
                for second in (0, 1):
                    for n in (0, 1):
                        src = i + 8 * first + 2 * v + n
                        t = lookup[src]
                        rows.append(
                            dict(
                                t,
                                op="chain",
                                id=f"chain:{len(rows)}",
                                src=src,
                                mid=t["gold"],
                                second=second,
                                gold=t["gold"] ^ second,
                            )
                        )
    return rows


def twins(seq):
    if len(seq) % 2:
        raise ValueError("odd length")
    return [seq[i ^ 1] for i in range(len(seq))]


def pair_counts(rows, pred):
    if len(rows) != len(pred) or len(rows) % 2:
        raise ValueError("length mismatch")
    out = dict(both=0, same=0, reverse=0, invalid=0, override=0, correct=0, illegal_tokens=0)
    for i in range(0, len(rows), 2):
        a, b = pred[i : i + 2]
        g, h = rows[i]["gold"], rows[i + 1]["gold"]
        if rows[i]["override"] is not None:
            out["override"] += int((a, b) == (g, h))
            continue
        out["illegal_tokens"] += int(a not in (0, 1)) + int(b not in (0, 1))
        out["correct"] += int(a == g) + int(b == h)
        if min(a, b) < 0 or max(a, b) > 1:
            tag = "invalid"
        elif a == b:
            tag = "same"
        elif (a, b) == (g, h):
            tag = "both"
        else:
            tag = "reverse"
        out[tag] += 1
    return out


def quartets(rows):
    return [[i + j for j in (0, 1, 8, 9)] for i in range(len(rows)) if i % 16 in (0, 2)]


def counts(rows, pred):
    c = pair_counts(rows, pred)
    exact = lambda g: all(pred[i] == rows[i]["gold"] for i in g)
    sets = quartets(rows)
    return dict(
        c,
        complete=sum(map(exact, sets)),
        orders=sum(exact(g + [j + 16 for j in g]) for g in sets if g[0] % 32 < 16),
    )


def pattern(rows, base_pred, targets):
    return dict(
        Counter(
            "".join("?" if t[i] < 0 else str(int(t[i] != base_pred[i])) for t in targets)
            for g in quartets(rows)
            if all(base_pred[j] == rows[j]["gold"] for j in g)
            for i in g
        )
    )
