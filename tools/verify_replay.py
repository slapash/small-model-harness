"""Independent deterministic replay verifier (does not import oracle or public)."""
from __future__ import annotations

import re


def _find(text, phrase):
    t = " ".join(str(text).lower().split())
    p = " ".join(str(phrase).lower().split())
    if not p:
        return False
    return re.search(r"(?<![a-z0-9_])" + re.escape(p) + r"(?![a-z0-9_])", t) is not None


def _aliases_match(text, entries):
    found = []
    for entry in entries:
        if any(_find(text, a) for a in entry.get("aliases", [])):
            found.append(entry["id"])
    return sorted(set(found))


def _latest_status(events, kind, target_id):
    matching = [e for e in events if e.get("target_kind") == kind and e.get("target_id") == target_id]
    if not matching:
        return "missing"
    latest = max(matching, key=lambda e: (e.get("seq", -1), str(e.get("event_id", ""))))
    st = latest.get("status")
    if st == "completed":
        return "completed"
    if st == "pending":
        return "pending"
    return "missing"


def _call_for(catalog, operation, values):
    tools = [t for t in catalog.get("tools", []) if t.get("operation") == operation]
    if len(tools) != 1:
        return None
    tool = tools[0]
    args = []
    for p in tool.get("params", []):
        role = p.get("role")
        if role not in values:
            return None
        args.append(values[role])
    return {"kind": "call", "tool": tool["name"], "args": args}


def replay_expected(state):
    """Independent re-derivation of handles, roles and exact next action from public state."""
    text = state.get("request", {}).get("text", "")
    cat = state.get("catalog", {})
    events = state.get("events", [])

    if any(_find(text, term) for term in cat.get("intent_terms", {}).get("no_action", [])):
        return {"kind": "NO_CALL"}

    records = _aliases_match(text, cat.get("records", []))
    limits = _aliases_match(text, cat.get("limits", []))
    dirs = set()
    overlaps = False
    compare_tools = [t for t in cat.get("tools", []) if t.get("operation") == "compare_dependent"]
    terms_by_key = {}
    for tool in compare_tools:
        for key, phrases in tool.get("direction_terms", {}).items():
            terms_by_key[key] = list(phrases)
            for ph in phrases:
                if _find(text, ph):
                    dirs.add(key)
    keys = list(terms_by_key.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if set(terms_by_key[keys[i]]) & set(terms_by_key[keys[j]]):
                overlaps = True

    ops = {}
    for t in cat.get("tools", []):
        ops.setdefault(t.get("operation"), []).append(t)
    ops_ok = all(len(ops.get(op, [])) == 1 for op in ("lookup_primary", "lookup_secondary", "compare_dependent"))
    if len(records) != 1 or len(limits) != 1 or len(dirs) != 1 or overlaps or not ops_ok:
        return {"kind": "CLARIFY"}

    rec_id = records[0]
    lim_id = limits[0]
    direction = next(iter(dirs))
    rs = _latest_status(events, "record", rec_id)
    ls = _latest_status(events, "limit", lim_id)
    if rs == "missing":
        return _call_for(cat, "lookup_primary", {"record_id": rec_id})
    if ls == "missing":
        return _call_for(cat, "lookup_secondary", {"limit_id": lim_id})
    if rs == "completed" and ls == "completed":
        return _call_for(cat, "compare_dependent", {"record_id": rec_id, "limit_id": lim_id, "direction": direction})
    if rs == "pending" or ls == "pending":
        return {"kind": "WAIT"}
    return {"kind": "CLARIFY"}


def verify_gold(state, gold):
    """Return (ok, expected); also verify role binding of call args by catalog param order."""
    expected = replay_expected(state)
    if expected != gold:
        return False, expected
    if isinstance(gold, dict) and gold.get("kind") == "call":
        tools = [t for t in state["catalog"]["tools"] if t.get("name") == gold.get("tool")]
        if len(tools) != 1 or not isinstance(gold.get("args"), list):
            return False, expected
        if len(gold["args"]) != len(tools[0].get("params", [])):
            return False, expected
    return True, expected
