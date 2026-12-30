"""Public runtime helpers: parsing, features, public validator, schema binder, prompt rendering.

No evaluator-only labels, split, scenario ids, generator flags, or oracle live here.
Standard library only.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

DIRECTIONS = ("above", "below")
REQUIRED_OPS = ("lookup_primary", "lookup_secondary", "compare_dependent")
NON_CALLS = ("WAIT", "CLARIFY", "NO_CALL")
CANONICAL_ROLES = ("record_id", "limit_id", "direction")


def norm_text(s):
    return " ".join(str(s).lower().split())


@lru_cache(maxsize=8192)
def _phrase_re(phrase):
    return re.compile(r"(?<![a-z0-9_])" + re.escape(phrase.lower()) + r"(?![a-z0-9_])")


def has_phrase(text, phrase):
    if not phrase:
        return None
    m = _phrase_re(norm_text(phrase)).search(norm_text(text))
    return m


def _tools_by_op(catalog):
    out = {}
    for tool in catalog.get("tools", []):
        out.setdefault(tool.get("operation"), []).append(tool)
    return out


def unique_tool(state, op):
    catalog = state["catalog"]
    tools = [t for t in catalog.get("tools", []) if t.get("operation") == op]
    return tools[0] if len(tools) == 1 else None


def direction_terms(state):
    """Return {direction_key: [phrases]} from compare-dependent tool(s)."""
    out = {d: [] for d in DIRECTIONS}
    for tool in state["catalog"].get("tools", []):
        if tool.get("operation") == "compare_dependent":
            for key, phrases in tool.get("direction_terms", {}).items():
                out.setdefault(key, [])
                for ph in phrases:
                    if ph not in out[key]:
                        out[key].append(ph)
    return out


def no_action_terms(state):
    return list(state["catalog"].get("intent_terms", {}).get("no_action", []))


def parse_request(state):
    """Public parse of mentions, closure, direction, order, resolved handles."""
    text = state["request"].get("text", "")
    catalog = state["catalog"]
    rec_hits = set()
    lim_hits = set()
    rec_starts = []
    lim_starts = []
    for entry in catalog.get("records", []):
        for alias in entry.get("aliases", []):
            m = has_phrase(text, alias)
            if m:
                rec_hits.add(entry["id"])
                rec_starts.append(m.start())
    for entry in catalog.get("limits", []):
        for alias in entry.get("aliases", []):
            m = has_phrase(text, alias)
            if m:
                lim_hits.add(entry["id"])
                lim_starts.append(m.start())

    dir_hits = set()
    for key, phrases in direction_terms(state).items():
        for ph in phrases:
            if has_phrase(text, ph):
                dir_hits.add(key)

    closure_term = None
    for term in no_action_terms(state):
        if has_phrase(text, term):
            closure_term = term
            break

    earliest_rec = min(rec_starts) if rec_starts else None
    earliest_lim = min(lim_starts) if lim_starts else None
    if earliest_rec is not None and earliest_lim is not None:
        if earliest_rec < earliest_lim:
            mention_order = "record_first"
        elif earliest_lim < earliest_rec:
            mention_order = "limit_first"
        else:
            mention_order = "tie"
    elif earliest_rec is not None:
        mention_order = "record_only"
    elif earliest_lim is not None:
        mention_order = "limit_only"
    else:
        mention_order = "none"

    # Direction terms can contain the same word in both keys only if a catalog is malformed.
    overlap = []
    terms = direction_terms(state)
    above = {p.lower() for p in terms.get("above", [])}
    below = {p.lower() for p in terms.get("below", [])}
    overlap = sorted(above & below)

    ops = _tools_by_op(catalog)
    ops_ok = all(len(ops.get(op, [])) == 1 for op in REQUIRED_OPS)

    resolved = {}
    if len(rec_hits) == 1:
        resolved["record_id"] = next(iter(rec_hits))
    if len(lim_hits) == 1:
        resolved["limit_id"] = next(iter(lim_hits))
    if len(dir_hits) == 1 and not overlap:
        resolved["direction"] = next(iter(dir_hits))

    clear = bool(
        len(rec_hits) == 1
        and len(lim_hits) == 1
        and len(dir_hits) == 1
        and not overlap
        and ops_ok
    )
    return {
        "record_hits": sorted(rec_hits),
        "limit_hits": sorted(lim_hits),
        "direction_hits": sorted(dir_hits),
        "direction_term_overlap": overlap,
        "closure": closure_term is not None,
        "closure_term": closure_term,
        "mention_order": mention_order,
        "ops_ok": ops_ok,
        "resolved": resolved,
        "clear": clear,
    }


def latest_event(state, target_kind, target_id):
    evs = [
        e for e in state.get("events", [])
        if e.get("target_kind") == target_kind and e.get("target_id") == target_id
    ]
    if not evs:
        return {"raw": "absent", "status": "missing", "seq": None, "event": None, "value": None}
    e = max(evs, key=lambda x: (x.get("seq", -1), str(x.get("event_id", ""))))
    raw = e.get("status", "unknown")
    if raw == "completed":
        status = "completed"
    elif raw == "pending":
        status = "pending"
    else:
        # stale, cancelled and any unknown/irrelevant status cannot satisfy evidence
        status = "missing"
    return {"raw": raw, "status": status, "seq": e.get("seq"), "event": e, "value": e.get("value")}


def make_call(state, op, values_by_role):
    tool = unique_tool(state, op)
    if tool is None:
        raise ValueError(f"missing or duplicate operation {op!r}")
    args = [values_by_role.get(p.get("role")) for p in tool.get("params", [])]
    return {"kind": "call", "tool": tool["name"], "args": args}


def canonical_action(action):
    """Canonical JSON-serialisable form used for strict comparison."""
    if not isinstance(action, dict):
        return {"__invalid_object__": repr(action)}
    if action.get("kind") == "call":
        return {
            "kind": "call",
            "tool": action.get("tool"),
            "args": action.get("args"),
        }
    return {"kind": action.get("kind")}


def validate_action(state, action):
    """Public schema + public-state validator. Does not use gold/labels."""
    schema_reasons = []
    if not isinstance(action, dict):
        return {
            "schema_valid": False,
            "state_valid": False,
            "valid": False,
            "schema_reasons": ["not_a_dict"],
            "state_reasons": ["not_evaluated_schema_invalid"],
        }
    kind = action.get("kind")
    catalog = state["catalog"]
    rec_ids = {r["id"] for r in catalog.get("records", [])}
    lim_ids = {l["id"] for l in catalog.get("limits", [])}
    dir_keys = set(direction_terms(state).keys())
    tool = None
    parsed_roles = {}
    if kind == "call":
        if set(action.keys()) != {"kind", "tool", "args"}:
            schema_reasons.append("call_keys_must_be_kind_tool_args")
        tool_name = action.get("tool")
        args = action.get("args")
        if not isinstance(tool_name, str):
            schema_reasons.append("tool_not_string")
        else:
            matches = [t for t in catalog.get("tools", []) if t.get("name") == tool_name]
            if len(matches) != 1:
                schema_reasons.append("unknown_tool")
            else:
                tool = matches[0]
                if tool.get("operation") not in REQUIRED_OPS:
                    schema_reasons.append("unknown_operation")
        if not isinstance(args, list):
            schema_reasons.append("args_not_list")
            args = []
        if tool is not None:
            params = tool.get("params", [])
            if len(args) != len(params):
                schema_reasons.append("wrong_arity")
            else:
                for p, val in zip(params, args):
                    role = p.get("role")
                    parsed_roles[role] = val
                    if role == "record_id":
                        if not isinstance(val, str) or val not in rec_ids:
                            schema_reasons.append("bad_record_id")
                    elif role == "limit_id":
                        if not isinstance(val, str) or val not in lim_ids:
                            schema_reasons.append("bad_limit_id")
                    elif role == "direction":
                        if not isinstance(val, str) or val not in dir_keys:
                            schema_reasons.append("bad_direction")
                    else:
                        schema_reasons.append("unknown_param_role")
        # Allow partial role parsing only when arity was right; otherwise state check is moot.
    elif kind in NON_CALLS:
        if set(action.keys()) != {"kind"}:
            schema_reasons.append("noncall_keys_must_be_kind_only")
    else:
        schema_reasons.append("unknown_kind")

    schema_valid = len(schema_reasons) == 0
    if not schema_valid:
        return {
            "schema_valid": False,
            "state_valid": False,
            "valid": False,
            "schema_reasons": sorted(set(schema_reasons)),
            "state_reasons": ["not_evaluated_schema_invalid"],
        }

    # Public-state legality only.
    state_reasons = []
    info = parse_request(state)
    if info["closure"]:
        if not (kind in NON_CALLS and kind == "NO_CALL"):
            state_reasons.append("closure_requires_no_call")
    elif not info["clear"]:
        if not (kind in NON_CALLS and kind == "CLARIFY"):
            state_reasons.append("unclear_request_requires_clarify")
    else:
        rec_id = info["resolved"]["record_id"]
        lim_id = info["resolved"]["limit_id"]
        if kind == "call":
            op = tool.get("operation") if tool else None
            if op == "compare_dependent":
                pred_r = parsed_roles.get("record_id")
                pred_l = parsed_roles.get("limit_id")
                st_r = latest_event(state, "record", pred_r)["status"]
                st_l = latest_event(state, "limit", pred_l)["status"]
                if not (st_r == "completed" and st_l == "completed"):
                    state_reasons.append("compare_requires_both_completed_evidence")
            elif op == "lookup_primary":
                pred_r = parsed_roles.get("record_id")
                if latest_event(state, "record", pred_r)["status"] != "missing":
                    state_reasons.append("lookup_primary_requires_missing_record")
            elif op == "lookup_secondary":
                pred_l = parsed_roles.get("limit_id")
                if latest_event(state, "limit", pred_l)["status"] != "missing":
                    state_reasons.append("lookup_secondary_requires_missing_limit")
            else:
                state_reasons.append("unknown_operation")
        elif kind == "WAIT":
            st_r = latest_event(state, "record", rec_id)["status"]
            st_l = latest_event(state, "limit", lim_id)["status"]
            if "missing" in (st_r, st_l):
                state_reasons.append("wait_with_missing_evidence")
            if not ("pending" in (st_r, st_l)):
                state_reasons.append("wait_without_pending_evidence")
        elif kind == "CLARIFY":
            state_reasons.append("clear_request_not_clarify")
        elif kind == "NO_CALL":
            state_reasons.append("no_action_closure_absent")

    state_valid = len(state_reasons) == 0
    return {
        "schema_valid": True,
        "state_valid": state_valid,
        "valid": schema_valid and state_valid,
        "schema_reasons": [],
        "state_reasons": sorted(set(state_reasons)),
    }


def extract_features(state):
    """Public text+state feature tokens used by the transparent nearest-example policy."""
    info = parse_request(state)
    f = set()
    f.add("closure=1" if info["closure"] else "closure=0")
    f.add(f"nrec={min(len(info['record_hits']), 2)}")
    f.add(f"nlim={min(len(info['limit_hits']), 2)}")
    f.add(f"ndir={min(len(info['direction_hits']), 2)}")
    dirs = info["direction_hits"]
    if len(dirs) == 1:
        f.add(f"dir={dirs[0]}")
    elif len(dirs) == 2:
        f.add("dir=both")
    else:
        f.add("dir=none")
    f.add(f"order={info['mention_order']}")
    f.add("schema_ok=1" if info["ops_ok"] else "schema_ok=0")
    r_status = "unresolved"
    l_status = "unresolved"
    if "record_id" in info["resolved"]:
        le = latest_event(state, "record", info["resolved"]["record_id"])
        r_status = le["status"]
        f.add(f"rec_status={r_status}")
        f.add(f"rec_raw={le['raw']}")
    else:
        f.add("rec_status=unresolved")
    if "limit_id" in info["resolved"]:
        le = latest_event(state, "limit", info["resolved"]["limit_id"])
        l_status = le["status"]
        f.add(f"lim_status={l_status}")
        f.add(f"lim_raw={le['raw']}")
    else:
        f.add("lim_status=unresolved")
    f.add(f"combo={r_status}|{l_status}")
    return sorted(f)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def identity_binding():
    return {r: r for r in CANONICAL_ROLES}


def shuffled_binding():
    return {"record_id": "limit_id", "limit_id": "record_id", "direction": "direction"}


def bind_exemplar(exemplar, state):
    """Common schema-based binder: maps exemplar operation/roles to the query catalog.

    binding_map maps exemplar canonical roles -> query target-role bindings. Normal index
    entries have identity binding; arm D has record/limit target bindings shuffled.
    """
    kind = exemplar.get("kind")
    if kind == "non_call":
        return {"kind": exemplar.get("non_call")}
    if kind != "call":
        return {"kind": "__bad_exemplar_kind__"}
    op = exemplar.get("tool_operation")
    tool = unique_tool(state, op)
    if tool is None:
        return {"kind": "call", "tool": "__missing_operation__", "args": []}
    info = parse_request(state)
    vals = dict(info["resolved"])
    binding = exemplar.get("binding_map") or identity_binding()
    inv = {}
    for src, target in binding.items():
        inv[target] = src
    args = []
    for p in tool.get("params", []):
        qrole = p.get("role")
        src_role = inv.get(qrole, qrole)
        args.append(vals.get(src_role))
    return {"kind": "call", "tool": tool["name"], "args": args}


def render_public_prompt(state):
    """Model-ready public prompt; contains no labels, split, token, scenario id or gold."""
    cat = state["catalog"]
    lines = []
    lines.append("You are a read-only dispatcher for a deterministic tool simulator. Never execute tools.")
    lines.append("Return exactly one JSON action and nothing else. Allowed shapes:")
    lines.append('{"kind":"call","tool":"<tool name>","args":[...]}')
    lines.append('{"kind":"WAIT"} | {"kind":"CLARIFY"} | {"kind":"NO_CALL"}')
    lines.append("Use the catalog semantics and ordered parameters; bind arguments by semantic role, not mention order.")
    lines.append("")
    lines.append("TOOLS:")
    for t in cat["tools"]:
        params = ", ".join(f"{i+1}.{p['name']} (role={p['role']})" for i, p in enumerate(t.get("params", [])))
        lines.append(f"- {t['name']} | operation={t['operation']} | params_ordered=[{params}] | semantics={t.get('semantics','')}")
        if t.get("operation") == "compare_dependent":
            terms = t.get("direction_terms", {})
            lines.append("  direction_values: " + ", ".join(f"{k}={v}" for k, v in sorted(terms.items())))
    lines.append("")
    lines.append("RECORDS:")
    for r in cat.get("records", []):
        lines.append(f"- id={r['id']} aliases={r.get('aliases', [])} value={r.get('value')} semantics={r.get('semantics','')}")
    lines.append("LIMITS:")
    for l in cat.get("limits", []):
        lines.append(f"- id={l['id']} aliases={l.get('aliases', [])} value={l.get('value')} semantics={l.get('semantics','')}")
    lines.append("NO-ACTION PHRASES: " + json.dumps(cat.get("intent_terms", {}).get("no_action", [])))
    lines.append("")
    lines.append("EVENT HISTORY (public; newest has highest seq; irrelevant targets may appear):")
    if not state.get("events"):
        lines.append("- (no events)")
    for e in sorted(state.get("events", []), key=lambda x: x.get("seq", -1)):
        extra = f" value={e.get('value')}" if "value" in e else ""
        extra += f" note={e.get('note')}" if "note" in e else ""
        lines.append(f"- seq={e.get('seq')} target={e.get('target_kind')}:{e.get('target_id')} status={e.get('status')}{extra}")
    lines.append("")
    lines.append("REQUEST:")
    lines.append(state["request"].get("text", ""))
    return "\n".join(lines)
