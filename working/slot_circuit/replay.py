"""Offline audit and replay for the native-slot argument transplant & lookup circuit study."""

import json
import math
import re
from pathlib import Path
from panel import ARMS, ATT, CODES, DEPTHS, KEY, TRACE, counts, pattern, quartets, trials, twins

ROOT = Path(__file__).resolve().parent


def _need(cond, why):
    if not cond:
        raise ValueError(why)


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _decode(seq, codes, n=256):
    _need(isinstance(seq, list) and len(seq) == n, "wrong prediction count")
    ans = []
    for item in seq:
        _need(isinstance(item, list) and len(item) == 3, "bad row shape")
        tok, a, b = item
        _need(isinstance(tok, int) and tok >= 0 and _finite(a) and _finite(b), "invalid logit row")
        if tok not in codes:
            ans.append(-1)
            continue
        winner = min(zip((-a, -b), codes))[1]
        _need(winner == tok, "argmax conflict")
        ans.append(codes.index(tok))
    return ans


def _validate_donors(arm):
    data = json.loads((ROOT / "results" / f"{arm}-donors.json").read_text(encoding="utf-8"))
    seq = data["tokens"]
    n = len(KEY) + 1
    _need(len(seq) == n and all(t and all(isinstance(x, int) and x >= 0 for x in t) for t in seq), "donor tokens")
    _need(len({t[-1] for t in seq}) == n and len({tuple(t[:-1]) for t in seq}) == 1, "donor prefix alignment")
    _need(set(data["sha"]) == set(map(str, DEPTHS)), "donor depth set")
    for hashes in data["sha"].values():
        _need(len(hashes) == len(set(hashes)) == n and all(re.fullmatch(r"[a-f0-9]{64}", s) for s in hashes), "donor sha")
    return seq


def replay_single(arm, op):
    data = json.loads((ROOT / "results" / f"{arm}-{op}.json").read_text(encoding="utf-8"))
    rows = trials(op)
    out = data["out"]
    _need(data["rows"] == rows, f"{arm}-{op}: row identity mismatch")
    expected_modes = set("visible blank bank dictionary cue opposite delta".split()) | {f"slot{d}" for d in DEPTHS}
    if op == "lookup":
        expected_modes |= {f"cue{j}.{m}" for j in TRACE for m in (1, 8, 9)}
        expected_modes |= {f"arg{j}" for j in TRACE}
        expected_modes |= {f"att{j}" for j in ATT}
    _need(set(out) == expected_modes, f"{arm}-{op}: unexpected modes")
    preds = {k: _decode(v, CODES[op], 256) for k, v in out.items()}
    _need(out["slot23"] == out["blank"] == twins(out["blank"]), "terminal/blank invariant failed")
    _need(out["opposite"] == twins(out["slot2"]), "opposite donor invariant failed")
    ok_read = [KEY[i] == r["key"] for i, r in zip(data["which"], rows)]
    _need(all(not flag or x == y for flag, x, y in zip(ok_read, out["dictionary"], out["slot2"])), "dictionary consistency")
    scores = {k: counts(rows, v) for k, v in preds.items()}
    result = {
        "scores": {k: {m: scores[k][m] for m in ("both", "complete", "override", "same", "reverse", "invalid")} for k in scores},
        "dict_read_sensitive": sum(a for a, r in zip(ok_read, rows) if r["override"] is None),
        "dict_read_all": sum(ok_read),
    }
    if op == "lookup":
        for mask in (1, 8, 9):
            _need(out[f"cue23.{mask}"] == [out["slot2"][i ^ mask] for i in range(256)], "terminal cue swap")
        base = preds["slot2"]
        good = [i for g in quartets(rows) if all(base[j] == rows[j]["gold"] for j in g) for i in g]
        _need(len(good) == scores["slot2"]["complete"] * 4, "eligible quartet count")
        result["eligible"] = len(good)
        result["patterns"] = {str(j): pattern(rows, base, [preds[f"cue{j}.{m}"] for m in (1, 8, 9)]) for j in TRACE}
        result["flip"] = {k: sum(preds[k][i] == 1 - base[i] for i in good) for k in preds if k.startswith(("arg", "att"))}
    return result


def replay_all():
    donor_tokens = [_validate_donors(arm) for arm in ARMS]
    _need(all(t == donor_tokens[0] for t in donor_tokens), "cross-arm donor token drift")
    return {arm: {op: replay_single(arm, op) for op in ("lookup", "check")} for arm in ARMS}


if __name__ == "__main__":
    print(json.dumps(replay_all(), indent=2, sort_keys=True))
