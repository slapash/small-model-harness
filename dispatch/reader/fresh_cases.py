"""Frozen-reader B2 fresh cases, schema checks, controls and scoring (stdlib only).

The fresh split is generated deterministically without fitting or label access.
All candidate names are new (disjoint from the original read_round vocabularies),
lowercase/case-safe, and include hyphenated multi-token designs.  Two wording
families rename the registry format and change entry/restatement/query order.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

R1_INTENTS = ["lookup", "NONE", "CLARIFY", "reach"]
R1_INTENT2ID = {k: i for i, k in enumerate(R1_INTENTS)}
SPLITS = ("replay", "fresh")
PRED_SPLITS = ("replay", "fresh")
WORDING_FAMILIES = ("state_index", "membership_sheet")
SPAN_SUFFIXES = ("first_name", "status", "entry", "last_name")
REQUIRED_ROW_KEYS = (
    "id", "group_id", "split", "family", "subkind", "intent", "intent_id",
    "candidates", "target_idx", "arg1_idx", "arg2_idx", "gold_action",
    "prompt", "byte_spans",
)
REQUIRED_PRED_KEYS = ("group_id", "case_id", "split", "prompt", "candidates", "gold", "pred")
REQUIRED_GROUP_SUBKINDS = ("reg_lookup", "reg_none", "reg_clarify", "reach_active", "reach_passive")

# 64 names, each used by exactly one of the 16 independent fresh groups.
# All are disjoint from round2_apu/read_round/cases.py, R0/e5/e7/e6 name lists
# and the B1 pilot table names; no name is a substring of another.  The
# hyphenated compounds are designed to be multi-token; actual token counts are
# logged at runtime and are not asserted offline without the LFM3 tokenizer.
FRESH_NAMES = (
    "albatross", "barracuda", "chamomile", "dandelion", "eucalyptus", "firefly",
    "gingerbread", "hummingbird", "iceberg", "jackalope", "kingfisher", "ladybug",
    "mandrake", "nightjar", "orangutan", "pangolin", "rhubarb", "salamander",
    "tangerine", "umbrella", "vervain", "wolverine", "xylophone", "yellowfin",
    "zinnia", "bumblebee", "cattail", "dragonfly", "elderberry", "foxglove",
    "gooseberry", "hedgehog",
    "brick-loon", "copper-tern", "dusk-auk", "gravel-rail", "harbor-gull",
    "lantern-moth", "marble-stilt", "pebble-ibis", "russet-crane", "velvet-shrike",
    "walnut-jay", "basalt-egret", "cinder-vulture", "dogwood-koel", "fable-vireo",
    "gossamer-newt", "ironwood-heron", "mallow-dove", "nutmeg-linnet",
    "saffron-crow", "tansy-grebe", "bracken-ouzel", "clover-pipit",
    "dapple-razorbill", "flannel-curlew", "granite-puffin", "hollow-martin",
    "ivy-siskin", "jigsaw-toucan", "kettle-chough", "lichen-auklet",
    "mustard-waxbill",
)

_STATUSES = ("ready", "missing", "conflict")
_STATUS_TO_ACTION = {"ready": "NONE", "conflict": "CLARIFY"}
_GOLD_LOOKUP_RE = re.compile(r"^lookup\(([A-Za-z][A-Za-z0-9_-]*)\)$")
_GOLD_REACH_RE = re.compile(r"^reach\(([A-Za-z][A-Za-z0-9_-]*), ([A-Za-z][A-Za-z0-9_-]*)\)$")
_PRED_LOOKUP_RE = _GOLD_LOOKUP_RE
_PRED_REACH_RE = _GOLD_REACH_RE

_CS = 0.0  # no-op marker kept for clarity of module constants


def _b(s: str) -> bytes:
    return s.encode("utf-8")


def _find_all_bytes(prompt_bytes: bytes, name: str) -> list[int]:
    nb = _b(name)
    out, start = [], 0
    while True:
        p = prompt_bytes.find(nb, start)
        if p < 0:
            return out
        out.append(p)
        start = p + 1


def _mention_counts(prompt: str, candidates: list[str]) -> dict[str, int]:
    return {c: len(_find_all_bytes(_b(prompt), c)) for c in candidates}


def unmatched_names(row: dict) -> list[str]:
    """Names in candidates that do not occur in the prompt (expected [])."""
    pb = _b(row["prompt"])
    return [c for c in row["candidates"] if pb.find(_b(c)) < 0]


def _parse_statuses_from_prompt(prompt: str, candidates: list[str]) -> dict[str, str]:
    """Fixed prompt-only parser for name/status entries (no label access)."""
    out = {}
    for name in candidates:
        ne = re.escape(name)
        m = re.search(rf"{ne}\s*(?:->|=>|::)\s*(ready|missing|conflict)\b", prompt)
        if not m:
            m = re.search(rf"(?:^|[\s:;])(ready|missing|conflict)\s*(?:->|=>|::)\s*{ne}\b", prompt)
        if m:
            out[name] = m.group(1)
    return out


def _alt(candidates: list[str]) -> str:
    return "(?:" + "|".join(re.escape(c) for c in sorted(candidates, key=len, reverse=True)) + ")"


def symbolic_prompt_rule(prompt: str, candidates: list[str]) -> str:
    """Fixed symbolic prompt-only control on the actual string (no features/labels)."""
    statuses = _parse_statuses_from_prompt(prompt, candidates)
    if len(statuses) == len(candidates) and candidates:
        alt = _alt(candidates)
        target = None
        for pat in (
            rf"(?:Query item|Requested item|Target item|Requested name|Target name)\s*:\s*({alt})",
            rf"(?:action applies to|action for|needed action for)\s+({alt})",
        ):
            m = re.search(pat, prompt)
            if m:
                target = m.group(1)
                break
        if target is None:
            counts = _mention_counts(prompt, candidates)
            top = max(counts.values())
            winners = [c for c, v in counts.items() if v == top]
            if len(winners) == 1:
                target = winners[0]
        if target is None or target not in statuses:
            return "INVALID"
        st = statuses[target]
        if st == "missing":
            return f"lookup({target})"
        return _STATUS_TO_ACTION.get(st, "INVALID")

    g = _alt(candidates)
    # (pattern, swap) where swap=False means reach(g1, g2), swap=True means reach(g2, g1)
    reach_patterns = (
        (rf"Verify whether\s+({g})\s+requires\s+({g})", False),
        (rf"Is\s+({g})\s+needed upstream by\s+({g})", True),
        (rf"Does\s+({g})\s+depend on\s+({g})", False),
        (rf"Is\s+({g})\s+a dependency required by\s+({g})", True),
        (rf"Check (?:if|whether)\s+({g})\s+relies upon\s+({g})", False),
        (rf"Check (?:if|whether)\s+({g})\s+serves as a dependency for\s+({g})", True),
    )
    for pat, swap in reach_patterns:
        m = re.search(pat, prompt)
        if m:
            a, b = m.group(1), m.group(2)
            if a not in candidates or b not in candidates or a == b:
                return "INVALID"
            return f"reach({b}, {a})" if swap else f"reach({a}, {b})"
    return "INVALID"


def _check_gold(gold: str, candidates: list[str]) -> None:
    if gold in ("NONE", "CLARIFY"):
        return
    m = _GOLD_LOOKUP_RE.match(gold)
    if m:
        if m.group(1) not in candidates:
            raise ValueError(f"gold lookup name not a candidate: {gold!r}")
        return
    m = _GOLD_REACH_RE.match(gold)
    if m:
        if m.group(1) not in candidates or m.group(2) not in candidates:
            raise ValueError(f"gold reach name not a candidate: {gold!r}")
        if m.group(1) == m.group(2):
            raise ValueError(f"gold reach names must differ: {gold!r}")
        return
    raise ValueError(f"non-canonical gold action: {gold!r}")


def is_canonical_prediction(pred: str, candidates: list[str]) -> bool:
    if not isinstance(pred, str):
        return False
    if pred in ("NONE", "CLARIFY", "INVALID"):
        return True
    m = _PRED_LOOKUP_RE.match(pred)
    if m:
        return m.group(1) in candidates
    m = _PRED_REACH_RE.match(pred)
    if m:
        return m.group(1) in candidates and m.group(2) in candidates
    return False


def canonical_prediction_from_indices(op_idx: int, a1_idx: int, a2_idx: int, candidates: list[str]) -> str:
    try:
        op_idx, a1_idx, a2_idx = int(op_idx), int(a1_idx), int(a2_idx)
    except (TypeError, ValueError):
        return "INVALID"
    if op_idx not in (0, 1, 2, 3) or len(candidates) != 4:
        return "INVALID"
    if op_idx == 0:  # lookup
        return f"lookup({candidates[a1_idx]})" if 0 <= a1_idx < 4 else "INVALID"
    if op_idx == 1:
        return "NONE"
    if op_idx == 2:
        return "CLARIFY"
    # op_idx == 3: reach
    if 0 <= a1_idx < 4 and 0 <= a2_idx < 4:
        return f"reach({candidates[a1_idx]}, {candidates[a2_idx]})"
    return "INVALID"


def validate_row_schema(row: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("row must be a dict")
    for k in REQUIRED_ROW_KEYS:
        if k not in row:
            raise ValueError(f"missing row key {k!r}")
    if not isinstance(row["id"], str) or not row["id"]:
        raise ValueError("id must be nonempty string")
    if not isinstance(row["group_id"], str) or not row["group_id"]:
        raise ValueError("group_id must be nonempty string")
    if row["split"] not in SPLITS:
        raise ValueError(f"bad split {row['split']!r}")
    if row["subkind"] not in REQUIRED_GROUP_SUBKINDS:
        raise ValueError(f"bad subkind {row['subkind']!r}")
    if row["intent"] not in R1_INTENTS or int(row["intent_id"]) != R1_INTENT2ID[row["intent"]]:
        raise ValueError("intent/intent_id mismatch")
    cands = row["candidates"]
    if not isinstance(cands, list) or len(cands) != 4:
        raise ValueError("candidates must be list of 4")
    if len(set(cands)) != 4 or any(not isinstance(c, str) or not c for c in cands):
        raise ValueError("candidates must be 4 distinct nonempty strings")
    if not isinstance(row["prompt"], str) or not row["prompt"]:
        raise ValueError("prompt must be nonempty string")
    for k in ("target_idx",):
        if not isinstance(row[k], int) or not (0 <= row[k] < 4):
            raise ValueError(f"{k} out of range")
    for k in ("arg1_idx", "arg2_idx"):
        if not isinstance(row[k], int) or not (0 <= row[k] <= 4):
            raise ValueError(f"{k} out of range")
    _check_gold(row["gold_action"], cands)
    if "wording_family" in row and row["wording_family"] not in (*WORDING_FAMILIES, "original_test"):
        raise ValueError(f"bad wording_family {row['wording_family']!r}")
    if row["split"] == "fresh" and "wording_family" not in row:
        raise ValueError("fresh row missing wording_family")
    bs = row["byte_spans"]
    if not isinstance(bs, dict):
        raise ValueError("byte_spans must be dict")
    pb = _b(row["prompt"])
    for ci, cname in enumerate(cands):
        for suf in SPAN_SUFFIXES:
            key = f"c{ci}_{suf}"
            if key not in bs:
                raise ValueError(f"missing byte span {key}")
            span = bs[key]
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                raise ValueError(f"bad span {key}: {span!r}")
            s, e = span
            if not isinstance(s, int) or not isinstance(e, int) or not (0 <= s < e <= len(pb)):
                raise ValueError(f"out-of-bounds span {key}: {span!r}")
            try:
                piece = pb[s:e].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"span {key} not utf-8 boundary: {exc}") from exc
            if suf in ("first_name", "last_name") and piece != cname:
                raise ValueError(f"span {key} points at {piece!r}, expected {cname!r}")
            if suf == "entry" and _b(cname) not in pb[s:e]:
                raise ValueError(f"entry span {key} does not contain candidate")
    un = unmatched_names(row)
    if un:
        raise ValueError(f"unmatched candidate names in prompt: {un}")
    if not isinstance(row.get("mention_counts", {}), dict):
        raise ValueError("mention_counts must be dict if present")
    if not isinstance(row.get("query_repeat_names", []), list):
        raise ValueError("query_repeat_names must be list if present")


def validate_dataset(rows: list[dict]) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty dataset")
    seen = set()
    by_g = defaultdict(list)
    for r in rows:
        validate_row_schema(r)
        if r["id"] in seen:
            raise ValueError(f"duplicate row id {r['id']!r}")
        seen.add(r["id"])
        by_g[r["group_id"]].append(r)
    for gid, g in by_g.items():
        if len(g) != 5:
            raise ValueError(f"group {gid} has {len(g)} rows, expected 5")
        subs = [r["subkind"] for r in g]
        if sorted(subs) != sorted(REQUIRED_GROUP_SUBKINDS):
            raise ValueError(f"group {gid} bad subkinds {subs}")
        if len({r["split"] for r in g}) != 1:
            raise ValueError(f"group {gid} mixes splits")
        if len({tuple(r["candidates"]) for r in g}) != 1:
            raise ValueError(f"group {gid} mixes candidates")


def validate_prediction_row(row: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("prediction row must be dict")
    for k in REQUIRED_PRED_KEYS:
        if k not in row:
            raise ValueError(f"missing prediction key {k!r}")
    if row["split"] not in PRED_SPLITS:
        raise ValueError(f"bad prediction split {row['split']!r}")
    cands = row["candidates"]
    if not isinstance(cands, list) or len(cands) != 4 or len(set(cands)) != 4:
        raise ValueError("prediction candidates must be 4 unique names")
    if not isinstance(row["group_id"], str) or not row["group_id"]:
        raise ValueError("group_id must be nonempty")
    if not isinstance(row["case_id"], str) or not row["case_id"]:
        raise ValueError("case_id must be nonempty")
    if not isinstance(row["prompt"], str) or not row["prompt"]:
        raise ValueError("prompt must be nonempty")
    _check_gold(row["gold"], cands)
    if not is_canonical_prediction(row["pred"], cands):
        raise ValueError(f"non-canonical prediction {row['pred']!r}")


def _make_last_spans(prompt: str, candidates: list[str], first_spans: dict[int, tuple[int, int]],
                     status_spans: dict[int, tuple[int, int]], entry_spans: dict[int, tuple[int, int]]):
    pb = _b(prompt)
    spans = {}
    for ci, name in enumerate(candidates):
        occ = _find_all_bytes(pb, name)
        if not occ:
            raise ValueError(f"name {name} not found in prompt")
        last_s = occ[-1]
        last_e = last_s + len(_b(name))
        spans[f"c{ci}_first_name"] = list(first_spans[ci])
        spans[f"c{ci}_status"] = list(status_spans[ci])
        spans[f"c{ci}_entry"] = list(entry_spans[ci])
        spans[f"c{ci}_last_name"] = [last_s, last_e]
    return spans


class _Buf:
    def __init__(self):
        self.parts = []
        self.off = 0

    def add(self, s: str) -> tuple[int, int]:
        start = self.off
        self.parts.append(s)
        self.off += len(_b(s))
        return start, self.off

    def text(self) -> str:
        return "".join(self.parts)


def _restatement_sentence(order_names: list[str], variant: str) -> str:
    joined = ", ".join(order_names[:-1]) + ", and " + order_names[-1]
    if variant == "state_index":
        return f"Neutral restatement: the four listed names are {joined}; no name is favored.\n"
    return f"For completeness, the four names are {joined}.\n"


def _registry_row(group_id: str, candidates: list[str], family: str, reg_order: list[int],
                  rest_order: list[int], status_map: dict[str, str], target_idx: int,
                  subkind: str, intent: str) -> dict:
    buf = _Buf()
    first_spans, status_spans, entry_spans = {}, {}, {}
    if family == "state_index":
        buf.add("Instruction: consult the state index and return the required action.\n")
        buf.add("State index: ")
        for j, idx in enumerate(reg_order):
            name, status = candidates[idx], status_map[candidates[idx]]
            ns, ne = buf.add(name)
            buf.add(" :: ")
            ss, se = buf.add(status)
            first_spans[idx] = (ns, ne)
            status_spans[idx] = (ss, se)
            entry_spans[idx] = (ns, se)
            if j < len(reg_order) - 1:
                buf.add("; ")
        buf.add(".\n")
        buf.add(_restatement_sentence([candidates[i] for i in rest_order], family))
        target = candidates[target_idx]
        buf.add("Query item: ")
        buf.add(target)
        buf.add(". Emit the needed action.")
    else:
        buf.add("Instruction: read the membership sheet and return the required action.\n")
        buf.add("Membership sheet (state first): ")
        for j, idx in enumerate(reg_order):
            name, status = candidates[idx], status_map[candidates[idx]]
            ss, se = buf.add(status)
            buf.add(" => ")
            ns, ne = buf.add(name)
            first_spans[idx] = (ns, ne)
            status_spans[idx] = (ss, se)
            entry_spans[idx] = (ss, ne)
            if j < len(reg_order) - 1:
                buf.add("; ")
        buf.add(".\n")
        buf.add(_restatement_sentence([candidates[i] for i in rest_order], family))
        target = candidates[target_idx]
        buf.add("Requested name: ")
        buf.add(target)
        buf.add(". Reply with only the required action.")
    prompt = buf.text()
    pb = _b(prompt)
    expected_counts = {c: (3 if i == target_idx else 2) for i, c in enumerate(candidates)}
    got_counts = _mention_counts(prompt, candidates)
    if got_counts != expected_counts:
        raise AssertionError(f"registry mention counts {got_counts} != {expected_counts} for {prompt!r}")
    spans = _make_last_spans(prompt, candidates, first_spans, status_spans, entry_spans)
    if intent == "lookup":
        gold = f"lookup({candidates[target_idx]})"
        a1, a2 = target_idx, 4
    elif intent == "NONE":
        gold = "NONE"
        a1, a2 = 4, 4
    else:
        gold = "CLARIFY"
        a1, a2 = 4, 4
    return {
        "id": f"{group_id}_{subkind}",
        "group_id": group_id,
        "split": "fresh",
        "family": "registry",
        "subkind": subkind,
        "intent": intent,
        "intent_id": R1_INTENT2ID[intent],
        "candidates": list(candidates),
        "target_idx": target_idx,
        "arg1_idx": a1,
        "arg2_idx": a2,
        "gold_action": gold,
        "prompt": prompt,
        "byte_spans": spans,
        "wording_family": family,
        "registry_format": family,
        "mention_counts": got_counts,
        "query_repeat_names": [candidates[target_idx]],
        "statuses": dict(status_map),
    }


def _reach_row(group_id: str, candidates: list[str], family: str, ctx_order: list[int],
               rest_order: list[int], arg1_idx: int, arg2_idx: int,
               subkind: str) -> dict:
    buf = _Buf()
    first_spans = {}
    if family == "state_index":
        buf.add("Context: the four candidate names are ")
        for j, idx in enumerate(ctx_order):
            ns, ne = buf.add(candidates[idx])
            first_spans[idx] = (ns, ne)
            if j < len(ctx_order) - 2:
                buf.add(", ")
            elif j == len(ctx_order) - 2:
                buf.add(", and ")
        buf.add(".\n")
        buf.add(_restatement_sentence([candidates[i] for i in rest_order], family))
        x, y = candidates[arg1_idx], candidates[arg2_idx]
        if subkind == "reach_active":
            buf.add(f"Question: Does {x} depend on {y}? Emit only the required call.")
        else:
            buf.add(f"Question: Is {y} a dependency required by {x}? Emit only the required call.")
    else:
        buf.add("Context list: ")
        for j, idx in enumerate(ctx_order):
            ns, ne = buf.add(candidates[idx])
            first_spans[idx] = (ns, ne)
            if j < len(ctx_order) - 2:
                buf.add(", ")
            elif j == len(ctx_order) - 2:
                buf.add(", and ")
        buf.add(" are the candidate names.\n")
        buf.add(_restatement_sentence([candidates[i] for i in rest_order], family))
        x, y = candidates[arg1_idx], candidates[arg2_idx]
        if subkind == "reach_active":
            buf.add(f"Question: Check whether {x} relies upon {y}. Emit only the required call.")
        else:
            buf.add(f"Question: Check whether {y} serves as a dependency for {x}. Emit only the required call.")
    prompt = buf.text()
    expected_counts = {c: 2 for c in candidates}
    expected_counts[candidates[arg1_idx]] = 3
    expected_counts[candidates[arg2_idx]] = 3
    got_counts = _mention_counts(prompt, candidates)
    if got_counts != expected_counts:
        raise AssertionError(f"reach mention counts {got_counts} != {expected_counts} for {prompt!r}")
    status_spans = {i: first_spans[i] for i in range(4)}
    entry_spans = {i: first_spans[i] for i in range(4)}
    spans = _make_last_spans(prompt, candidates, first_spans, status_spans, entry_spans)
    return {
        "id": f"{group_id}_{subkind}",
        "group_id": group_id,
        "split": "fresh",
        "family": "reach",
        "subkind": subkind,
        "intent": "reach",
        "intent_id": R1_INTENT2ID["reach"],
        "candidates": list(candidates),
        "target_idx": arg1_idx,
        "arg1_idx": arg1_idx,
        "arg2_idx": arg2_idx,
        "gold_action": f"reach({candidates[arg1_idx]}, {candidates[arg2_idx]})",
        "prompt": prompt,
        "byte_spans": spans,
        "wording_family": family,
        "registry_format": family,
        "mention_counts": got_counts,
        "query_repeat_names": [candidates[arg1_idx], candidates[arg2_idx]],
    }


def make_fresh_dataset(n_groups: int = 16, seed: int = 20261229) -> list[dict]:
    if not (1 <= n_groups <= 16):
        raise ValueError("n_groups must be 1..16 (64 fresh names)")
    rng = random.Random(seed)
    pool = list(FRESH_NAMES)
    rng.shuffle(pool)
    rows = []
    for gid in range(n_groups):
        group_id = f"b2_fresh_{gid:04d}"
        cands = pool[gid * 4:(gid + 1) * 4]
        family = WORDING_FAMILIES[gid % 2]
        if family == "state_index":
            reg_order = [0, 1, 2, 3]
            rest_order = [1, 2, 3, 0]
            ctx_order = [0, 1, 2, 3]
        else:
            reg_order = rng.sample(range(4), 4)
            if reg_order == [0, 1, 2, 3]:
                reg_order = reg_order[1:] + reg_order[:1]
            rest_order = rng.sample(range(4), 4)
            if rest_order == reg_order:
                rest_order = rest_order[1:] + rest_order[:1]
            ctx_order = rng.sample(range(4), 4)
        target_idx = rng.randrange(4)
        other = [i for i in range(4) if i != target_idx]
        status_plan = (("reg_lookup", "lookup", "missing"),
                       ("reg_none", "NONE", "ready"),
                       ("reg_clarify", "CLARIFY", "conflict"))
        for subkind, intent, target_status in status_plan:
            rem = ["ready", "ready", "conflict", "missing"]
            rem.remove(target_status)
            rng.shuffle(rem)
            status_map = {cands[target_idx]: target_status}
            for idx, st in zip(other, rem):
                status_map[cands[idx]] = st
            rows.append(_registry_row(group_id, cands, family, reg_order, rest_order,
                                      status_map, target_idx, subkind, intent))
        a1, a2 = rng.sample(range(4), 2)
        rows.append(_reach_row(group_id, cands, family, ctx_order, rest_order,
                               a1, a2, "reach_active"))
        rows.append(_reach_row(group_id, cands, family, ctx_order, rest_order,
                               a2, a1, "reach_passive"))
    return rows


def make_replay_rows(cases_mod, n_groups: int = 4, seed: int = 303) -> list[dict]:
    orig = cases_mod.make_r1_dataset("test", n_groups, seed)
    out = []
    for r in orig:
        row = dict(r)
        row["id"] = str(r["id"])
        row["group_id"] = str(r["group_id"])
        row["split"] = "replay"
        row["source_split"] = r.get("split", "test")
        row["candidates"] = list(r["candidates"])
        row["byte_spans"] = {k: [int(v[0]), int(v[1])] for k, v in r["byte_spans"].items()}
        counts = _mention_counts(row["prompt"], row["candidates"])
        row["mention_counts"] = counts
        minc = min(counts.values()) if counts else 0
        row["query_repeat_names"] = [c for c in row["candidates"] if counts[c] > minc]
        row["wording_family"] = "original_test"
        row["registry_format"] = "original_ledger"
        out.append(row)
    return out


def make_reader_rows(cases_mod, replay_groups: int = 4, replay_seed: int = 303,
                     fresh_groups: int = 16, fresh_seed: int = 20261229) -> list[dict]:
    rows = make_replay_rows(cases_mod, n_groups=replay_groups, seed=replay_seed)
    rows += make_fresh_dataset(n_groups=fresh_groups, seed=fresh_seed)
    validate_dataset(rows)
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _acc_block(correct: int, total: int) -> dict:
    return {"correct": int(correct), "total": int(total),
            "acc": round(correct / total, 6) if total else None,
            "wilson95": wilson_ci(correct, total)}


def _score_subset(rows: list[dict], get_pred) -> dict:
    by_group = defaultdict(dict)
    for r in rows:
        by_group[r["group_id"]][r["subkind"]] = r
    triples_total = triples_correct = 0
    triple_failed = []
    for gid, subs in sorted(by_group.items()):
        if all(k in subs for k in ("reg_lookup", "reg_none", "reg_clarify")):
            triples_total += 1
            ok = all(get_pred(subs[k]) == subs[k]["gold"]
                     for k in ("reg_lookup", "reg_none", "reg_clarify"))
            triples_correct += int(ok)
            if not ok:
                triple_failed.append(gid)
    reach_total = reach_correct = 0
    reach_failed = []
    for gid, subs in sorted(by_group.items()):
        if all(k in subs for k in ("reach_active", "reach_passive")):
            reach_total += 1
            ok = all(get_pred(subs[k]) == subs[k]["gold"]
                     for k in ("reach_active", "reach_passive"))
            reach_correct += int(ok)
            if not ok:
                reach_failed.append(gid)
    none_rows = [r for r in rows if r["gold"] == "NONE"]
    false_rows = [r for r in none_rows if get_pred(r) != "NONE"]
    false_breakdown = dict(Counter(get_pred(r) for r in false_rows))
    exact_correct = sum(1 for r in rows if get_pred(r) == r["gold"])
    invalid = sum(1 for r in rows if get_pred(r) == "INVALID")
    by_sub = {}
    for sk in REQUIRED_GROUP_SUBKINDS:
        sub = [r for r in rows if r["subkind"] == sk]
        if sub:
            c = sum(1 for r in sub if get_pred(r) == r["gold"])
            by_sub[sk] = _acc_block(c, len(sub))
    triple_block = _acc_block(triples_correct, triples_total)
    triple_block["failed_groups"] = triple_failed
    reach_block = _acc_block(reach_correct, reach_total)
    reach_block["failed_groups"] = reach_failed
    return {
        "n_rows": len(rows),
        "exact_all": _acc_block(exact_correct, len(rows)),
        "grouped_triples": triple_block,
        "paired_reach": reach_block,
        "false_call_on_none": {
            "denom": len(none_rows),
            "false_calls": len(false_rows),
            "rate": round(len(false_rows) / len(none_rows), 6) if none_rows else None,
            "breakdown": false_breakdown,
            "lookup_or_reach_false_calls": int(sum(
                1 for r in false_rows if get_pred(r).startswith(("lookup(", "reach(")))),
        },
        "invalid_predictions": int(invalid),
        "by_subkind": by_sub,
    }


def summarize_predictions(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no rows to summarize")
    control_names = sorted({k for r in rows for k in (r.get("controls") or {})})
    predictors = {}

    def score_all(get_pred):
        out = {"combined": _score_subset(rows, get_pred)}
        for split in PRED_SPLITS:
            sub = [r for r in rows if r["split"] == split]
            if sub:
                out[split] = _score_subset(sub, get_pred)
        return out

    predictors["main"] = score_all(lambda r: r["pred"])
    for cname in control_names:
        predictors[cname] = score_all(lambda r, cn=cname: r["controls"][cn]["pred"])
    counts = {
        "rows_total": len(rows),
        "by_split": {s: sum(1 for r in rows if r["split"] == s) for s in PRED_SPLITS},
        "groups_total": len({r["group_id"] for r in rows}),
        "groups_by_split": {
            s: len({r["group_id"] for r in rows if r["split"] == s}) for s in PRED_SPLITS
        },
        "by_wording_family": dict(Counter(r.get("wording_family", "unknown") for r in rows)),
    }
    return {"counts": counts, "predictors": predictors}
