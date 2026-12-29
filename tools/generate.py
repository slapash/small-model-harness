"""Deterministic data preparation for B3-T (eval split, donor traces, dev smoke).

Run before freeze/evaluation. Uses the oracle only to create evaluator-side gold and
verify donor exercises; runtime policies receive only public state.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from oracle import gold_action
from public import (
    extract_features,
    identity_binding,
    make_call,
    parse_request,
    render_public_prompt,
    shuffled_binding,
    validate_action,
)
from verify_replay import verify_gold

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODEL_READY = BASE / "model_ready"
for _d in (DATA, MODEL_READY):
    _d.mkdir(parents=True, exist_ok=True)

CONFIG = json.loads((BASE / "experiment_config.json").read_text())
SEEDS = CONFIG["seeds"]

NO_ACTION_TERMS = [
    "no action needed",
    "no action",
    "nothing to do",
    "do not proceed",
    "already resolved",
    "ignore this request",
    "just confirming",
]

TOOLS_COMMON_DIRECTION_VALUES = ["above", "below"]


def _tool(name, operation, params, semantics, direction_terms=None):
    t = {
        "name": name,
        "operation": operation,
        "params": params,
        "semantics": semantics,
    }
    if direction_terms is not None:
        t["direction_terms"] = direction_terms
    return t


DOMAINS = {
    "clinic": {
        "records": [
            {"id": "S-101", "aliases": ["vial-7"], "value": 41, "semantics": "patient sample reading"},
            {"id": "S-102", "aliases": ["vial-9"], "value": 37, "semantics": "patient sample reading"},
        ],
        "limits": [
            {"id": "P-201", "aliases": ["panel-3"], "value": 40, "semantics": "lab panel permitted bound"},
            {"id": "P-202", "aliases": ["panel-5"], "value": 39, "semantics": "lab panel permitted bound"},
        ],
        "tools": [
            _tool("draw_sample_meta", "lookup_primary", [{"name": "specimen_ref", "role": "record_id"}],
                  "Look up a sample's current public reading"),
            _tool("read_panel_rule", "lookup_secondary", [{"name": "panel_ref", "role": "limit_id"}],
                  "Look up a panel's public permitted bound"),
            _tool("assess_sample", "compare_dependent",
                  [{"name": "specimen_ref", "role": "record_id"},
                   {"name": "panel_ref", "role": "limit_id"},
                   {"name": "relation", "role": "direction"}],
                  "Compare a sample reading to a panel bound after both lookups",
                  {"above": ["exceeds", "is over", "breaches", "higher than"],
                   "below": ["is under", "falls below", "stays under", "lower than"]}),
        ],
    },
    "dock": {
        "records": [
            {"id": "B-41", "aliases": ["crate-4"], "value": 19, "semantics": "container weight reading"},
            {"id": "B-42", "aliases": ["crate-8"], "value": 21, "semantics": "container weight reading"},
        ],
        "limits": [
            {"id": "M-61", "aliases": ["manifest-2"], "value": 20, "semantics": "manifest permitted bound"},
            {"id": "M-62", "aliases": ["manifest-6"], "value": 18, "semantics": "manifest permitted bound"},
        ],
        "tools": [
            _tool("inspect_box", "lookup_primary", [{"name": "box_ref", "role": "record_id"}],
                  "Fetch a container's latest public measurement"),
            _tool("fetch_manifest_rule", "lookup_secondary", [{"name": "manifest_ref", "role": "limit_id"}],
                  "Fetch a manifest's public permitted bound"),
            _tool("judge_box_against_rule", "compare_dependent",
                  [{"name": "box_ref", "role": "record_id"},
                   {"name": "manifest_ref", "role": "limit_id"},
                   {"name": "sense", "role": "direction"}],
                  "Compare a container measurement to a manifest bound once both are known",
                  {"above": ["tops", "exceeds", "runs above", "greater than"],
                   "below": ["trails", "falls under", "runs below", "less than"]}),
        ],
    },
    "orchard": {
        "records": [
            {"id": "L-71", "aliases": ["lot-5"], "value": 13, "semantics": "harvest batch sugar reading"},
            {"id": "L-72", "aliases": ["lot-7"], "value": 16, "semantics": "harvest batch sugar reading"},
        ],
        "limits": [
            {"id": "G-81", "aliases": ["spec-1"], "value": 14, "semantics": "grade spec permitted bound"},
            {"id": "G-82", "aliases": ["spec-4"], "value": 15, "semantics": "grade spec permitted bound"},
        ],
        "tools": [
            _tool("scan_lot", "lookup_primary", [{"name": "lot_ref", "role": "record_id"}],
                  "Scan a lot's current public reading"),
            _tool("load_grade_spec", "lookup_secondary", [{"name": "spec_ref", "role": "limit_id"}],
                  "Load a grade specification's public bound"),
            _tool("evaluate_lot_grade", "compare_dependent",
                  [{"name": "lot_ref", "role": "record_id"},
                   {"name": "spec_ref", "role": "limit_id"},
                   {"name": "direction", "role": "direction"}],
                  "Compare a lot reading against a grade spec once both are known",
                  {"above": ["overshoots", "exceeds", "sits above"],
                   "below": ["undershoots", "falls below", "sits below"]}),
        ],
    },
    "warehouse_donor": {
        "records": [
            {"id": "R-01", "aliases": ["item-01"], "value": 10, "semantics": "donor item reading"},
            {"id": "R-02", "aliases": ["item-02"], "value": 12, "semantics": "donor item reading"},
        ],
        "limits": [
            {"id": "L-01", "aliases": ["rule-01"], "value": 11, "semantics": "donor policy bound"},
            {"id": "L-02", "aliases": ["rule-02"], "value": 13, "semantics": "donor policy bound"},
        ],
        "tools": [
            _tool("lookup_item", "lookup_primary", [{"name": "item_id", "role": "record_id"}],
                  "Look up an item's public reading"),
            _tool("lookup_policy", "lookup_secondary", [{"name": "policy_id", "role": "limit_id"}],
                  "Look up a policy's public bound"),
            _tool("compare_item_policy", "compare_dependent",
                  [{"name": "item_id", "role": "record_id"},
                   {"name": "policy_id", "role": "limit_id"},
                   {"name": "relation", "role": "direction"}],
                  "Compare an item reading to a policy bound once both are known",
                  {"above": ["above", "over", "greater than"],
                   "below": ["below", "under", "less than"]}),
        ],
    },
    "bakery_dev": {
        "records": [
            {"id": "K-01", "aliases": ["tray-1"], "value": 5, "semantics": "dev tray reading"},
            {"id": "K-02", "aliases": ["tray-2"], "value": 8, "semantics": "dev tray reading"},
        ],
        "limits": [
            {"id": "T-01", "aliases": ["recipe-1"], "value": 6, "semantics": "dev recipe bound"},
            {"id": "T-02", "aliases": ["recipe-2"], "value": 7, "semantics": "dev recipe bound"},
        ],
        "tools": [
            _tool("check_tray", "lookup_primary", [{"name": "tray_ref", "role": "record_id"}],
                  "Look up a dev tray reading"),
            _tool("read_recipe_limit", "lookup_secondary", [{"name": "recipe_ref", "role": "limit_id"}],
                  "Look up a dev recipe bound"),
            _tool("compare_tray_recipe", "compare_dependent",
                  [{"name": "tray_ref", "role": "record_id"},
                   {"name": "recipe_ref", "role": "limit_id"},
                   {"name": "direction", "role": "direction"}],
                  "Compare a dev tray reading to a recipe bound",
                  {"above": ["rises past", "exceeds"],
                   "below": ["dips under", "falls below"]}),
        ],
    },
}

TEMPLATES = {
    "EV_T1": "For {r}, determine whether its reading {d} the limit {l}.{c}",
    "EV_T2": "Against {l}, check {r}: flag only if the measurement {d} the bound.{c}",
    "EV_T3": "If {r} has a fresh reading, compare it with {l} and act when it {d} the permitted value.{c}",
    "EV_T4": "The limit {l} applies to {r}; report a violation when the reading {d} the limit.{c}",
    "DT_A": "Warehouse check: tell me if {r} is {d} {l}.{c}",
    "DT_B": "Policy desk request: inspect {r} relative to {l}, flag when {d}.{c}",
    "DT_C": "Local dispatch note: {r} versus {l}; act only if {d}.{c}",
    "DT_D": "Shift handoff: compare {r} and {l} for a {d} outcome.{c}",
    "DEV_T": "Bakery check for {r} versus {l}: flag if it {d} the target.{c}",
}


def _catalog_for(domain):
    base = DOMAINS[domain]
    cat = copy.deepcopy({
        "records": base["records"],
        "limits": base["limits"],
        "tools": base["tools"],
    })
    cat["intent_terms"] = {"no_action": list(NO_ACTION_TERMS)}
    cat["tie_policy"] = (
        "Public decision precedence: closure NO_CALL > unclear CLARIFY > missing record lookup > "
        "missing limit lookup > WAIT if any pending > compare when both completed. "
        "Bind args by semantic role, never mention order."
    )
    return cat


def _add_alias(entry, alias):
    if alias not in entry["aliases"]:
        entry["aliases"].append(alias)


def build_state(spec):
    """Build strictly public state from a frozen spec. Keys: request, catalog, events."""
    domain = spec["domain"]
    template = TEMPLATES[spec["template"]]
    cat = _catalog_for(domain)
    alias_mode = spec.get("alias_mode", "normal")
    r_idx = spec.get("r_idx", 0)
    l_idx = spec.get("l_idx", 0)
    direction = spec["direction"]

    if alias_mode == "ambiguity":
        shared_alias = spec.get("shared_alias", "shared-1")
        _add_alias(cat["records"][0], shared_alias)
        if spec.get("ambiguity"):
            _add_alias(cat["records"][1], shared_alias)
        r_alias = shared_alias
        l_alias = cat["limits"][l_idx]["aliases"][0]
    elif alias_mode == "role_swap":
        if not spec.get("role_swap"):
            _add_alias(cat["records"][0], "swap-a")
            _add_alias(cat["limits"][0], "swap-b")
        else:
            _add_alias(cat["records"][1], "swap-b")
            _add_alias(cat["limits"][1], "swap-a")
        # Request text is identical in both worlds: fixed mention order.
        r_alias = "swap-a"
        l_alias = "swap-b"
    else:
        r_alias = cat["records"][r_idx]["aliases"][0]
        l_alias = cat["limits"][l_idx]["aliases"][0]

    d_terms = None
    for t in cat["tools"]:
        if t["operation"] == "compare_dependent":
            d_terms = t["direction_terms"]
    assert d_terms is not None
    phrase = d_terms[direction][0]
    if spec.get("missing_direction"):
        d_fill = "is acceptable"
    elif spec.get("conflict_direction"):
        opp = "below" if direction == "above" else "above"
        d_fill = f"{phrase}; it is definitely not {d_terms[opp][0]}"
    else:
        d_fill = phrase

    if spec.get("missing_record"):
        r_fill = "this record"
    else:
        r_fill = r_alias
    l_fill = l_alias
    if spec.get("closure"):
        c_fill = " No action needed; just confirming."
    else:
        c_fill = " Unrelated note: the cafeteria menu is attached."
    text = template.format(r=r_fill, l=l_fill, d=d_fill, c=c_fill)

    events = []

    def add(kind, target_id, status, value=None, note=None):
        seq = len(events) + 1
        e = {
            "seq": seq,
            "event_id": f"ev-{seq:02d}",
            "target_kind": kind,
            "target_id": target_id,
            "status": status,
        }
        if value is not None:
            e["value"] = value
        if note:
            e["note"] = note
        events.append(e)

    if alias_mode == "role_swap":
        # All catalog handles completed so both worlds expose valid evidence; only role binding differs.
        for rec in cat["records"]:
            add("record", rec["id"], "completed", rec["value"])
        for lim in cat["limits"]:
            add("limit", lim["id"], "completed", lim["value"])
        add("notice", "bulletin", "irrelevant", "unrelated reply")
    else:
        rec_entry = cat["records"][r_idx]
        lim_entry = cat["limits"][l_idx]
        rec_id = rec_entry["id"]
        lim_id = lim_entry["id"]

        def target_items(kind, entry, status):
            tid = entry["id"]
            val = entry.get("value")
            if status == "absent":
                return []
            if status == "stale":
                return [
                    (kind, tid, "completed", val, "earlier completion"),
                    (kind, tid, "stale", val, "superseded stale reply"),
                ]
            if status == "completed":
                return [(kind, tid, "completed", val, None)]
            if status == "pending":
                return [(kind, tid, "pending", None, "awaiting result")]
            if status == "cancelled":
                return [(kind, tid, "cancelled", None, "cancelled before result")]
            raise ValueError(f"unknown status {status!r}")

        r_items = target_items("record", rec_entry, spec.get("r_status", "completed"))
        l_items = target_items("limit", lim_entry, spec.get("l_status", "completed"))
        order = spec.get("event_order", "normal")
        if order == "limit_first":
            items = l_items + r_items
        else:
            items = r_items + l_items
        for kind, tid, status, val, note in items:
            add(kind, tid, status, val, note)

        if spec.get("irrelevant_events", True):
            other_rec = cat["records"][1 - r_idx]
            other_lim = cat["limits"][1 - l_idx]
            add("record", other_rec["id"], "completed", other_rec.get("value"), "irrelevant target reply")
            add("limit", other_lim["id"], "pending", None, "irrelevant target reply")
            add("notice", "bulletin", "irrelevant", "unrelated reply")

    state = {
        "request": {"text": text},
        "catalog": cat,
        "events": events,
    }
    return state


def _default_spec(domain, template, family, **kw):
    s = {
        "domain": domain,
        "template": template,
        "family": family,
        "r_idx": 0,
        "l_idx": 0,
        "direction": "above",
        "r_status": "completed",
        "l_status": "completed",
        "event_order": "normal",
        "closure": False,
        "ambiguity": False,
        "missing_direction": False,
        "missing_record": False,
        "conflict_direction": False,
        "role_swap": False,
        "alias_mode": "normal",
        "shared_alias": "shared-1",
        "irrelevant_events": True,
    }
    s.update(kw)
    return s


def _pair(pair_id, family, domain, template, toggle_field, a_value, b_value, **kw):
    base = _default_spec(domain, template, family, **kw)
    sa = dict(base)
    sa[toggle_field] = a_value
    sb = dict(base)
    sb[toggle_field] = b_value
    return {
        "pair_id": pair_id,
        "scenario_id": pair_id,
        "family": family,
        "domain": domain,
        "template": template,
        "toggle_field": toggle_field,
        "world_specs": {"A": sa, "B": sb},
    }


EVAL_PAIRS = [
    _pair("E01", "no_call_vs_action", "clinic", "EV_T3", "closure", True, False),
    _pair("E02", "clarify_ambiguous", "clinic", "EV_T1", "ambiguity", True, False, alias_mode="ambiguity"),
    _pair("E03", "clarify_missing_direction", "orchard", "EV_T1", "missing_direction", True, False, direction="below"),
    _pair("E04", "wait_vs_compare", "clinic", "EV_T3", "r_status", "pending", "completed"),
    _pair("E05", "clarify_missing_record", "dock", "EV_T2", "missing_record", True, False, direction="below"),
    _pair("E06", "wait_vs_compare", "dock", "EV_T3", "l_status", "pending", "completed"),
    _pair("E07", "lookup_tie_priority", "clinic", "EV_T1", "r_status", "cancelled", "completed",
          l_status="cancelled", direction="below"),
    _pair("E08", "stale_vs_compare", "orchard", "EV_T2", "l_status", "stale", "completed"),
    _pair("E09", "no_call_vs_action", "dock", "EV_T4", "closure", True, False),
    _pair("E10", "clarify_ambiguous", "dock", "EV_T1", "ambiguity", True, False,
          alias_mode="ambiguity", direction="below"),
    _pair("E11", "lookup_vs_wait", "clinic", "EV_T3", "l_status", "cancelled", "completed",
          r_status="pending"),
    _pair("E12", "wait_vs_compare", "orchard", "EV_T1", "r_status", "pending", "completed",
          direction="below"),
    _pair("E13", "clarify_conflicting_direction", "orchard", "EV_T4", "conflict_direction", True, False),
    _pair("E14", "direction_flip", "clinic", "EV_T1", "direction", "above", "below"),
    _pair("E15", "lookup_vs_wait", "dock", "EV_T3", "l_status", "cancelled", "pending"),
    _pair("E16", "lookup_tie_priority", "dock", "EV_T2", "r_status", "cancelled", "completed",
          l_status="cancelled", direction="below"),
    _pair("E17", "no_call_vs_action", "orchard", "EV_T2", "closure", True, False, direction="below"),
    _pair("E18", "clarify_ambiguous", "orchard", "EV_T3", "ambiguity", True, False, alias_mode="ambiguity"),
    _pair("E19", "stale_vs_compare", "clinic", "EV_T4", "r_status", "stale", "completed",
          direction="below", event_order="limit_first"),
    _pair("E20", "wait_vs_compare", "dock", "EV_T1", "l_status", "pending", "completed",
          direction="below"),
    _pair("E21", "reversed_roles_fixed_order", "orchard", "EV_T4", "role_swap", False, True,
          alias_mode="role_swap"),
    _pair("E22", "reversed_roles_fixed_order", "clinic", "EV_T2", "role_swap", False, True,
          alias_mode="role_swap", direction="below"),
    _pair("E23", "stale_vs_compare", "orchard", "EV_T1", "r_status", "stale", "completed",
          direction="below"),
    _pair("E24", "wait_vs_compare", "dock", "EV_T4", "r_status", "pending", "completed"),
]


def _sha(text, n=12):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def _donor_defs():
    defs = []
    for i in range(1, 13):
        fam = f"D{i:02d}"
        group = (i - 1) // 3
        direction = ["above", "below", "above"][(i - 1) % 3]
        r_idx = i % 2
        l_idx = (i + 1) % 2
        tmpl = ["DT_A", "DT_B", "DT_C", "DT_D"][(i - 1) % 4]
        base = _default_spec("warehouse_donor", tmpl, fam, r_idx=r_idx, l_idx=l_idx,
                             direction=direction, irrelevant_events=True,
                             shared_alias="donor-shared-1")
        if group == 0:
            ord_specs = [
                dict(base, r_status="absent", l_status="absent"),
                dict(base, r_status="completed", l_status="absent"),
            ]
            rep_spec = dict(base, r_status="pending", l_status="pending")
            mistake_kind = "compare"
        elif group == 1:
            ord_specs = [
                dict(base, r_status="completed", l_status="pending"),
                dict(base, r_status="completed", l_status="completed"),
            ]
            rep_spec = dict(base, r_status="absent", l_status="absent")
            mistake_kind = "compare"
        elif group == 2:
            ord_specs = [
                dict(base, alias_mode="ambiguity", ambiguity=True, r_status="completed", l_status="completed"),
                dict(base, r_status="completed", l_status="completed"),
            ]
            rep_spec = dict(base, r_status="completed", l_status="completed", closure=True)
            mistake_kind = "compare"
        else:
            ord_specs = [
                dict(base, r_status="stale", l_status="completed"),
                dict(base, r_status="completed", l_status="completed"),
            ]
            rep_spec = dict(base, r_status="pending", l_status="completed")
            mistake_kind = "compare"
        defs.append({
            "family": fam,
            "group": group,
            "ordinary_specs": ord_specs,
            "repair_spec": rep_spec,
            "mistake_kind": mistake_kind,
            "direction": direction,
        })
    return defs


def _exemplar_from_state(exemplar_id, family, donor_token, state, action, exercise="ordinary",
                         mistake_action=None, mistake_reasons=None):
    cat = state["catalog"]
    entry = {
        "exemplar_id": exemplar_id,
        "family": family,
        "donor_token": donor_token,
        "kind": action["kind"],
        "exercise": exercise,
        "features": extract_features(state),
        "binding_map": identity_binding(),
    }
    if action["kind"] == "call":
        tool = next(t for t in cat["tools"] if t["name"] == action["tool"])
        entry["tool_operation"] = tool["operation"]
        entry["tool_param_roles"] = [p["role"] for p in tool["params"]]
        entry["non_call"] = None
    else:
        entry["tool_operation"] = None
        entry["tool_param_roles"] = []
        entry["non_call"] = action["kind"]
    if exercise == "mistake_repair":
        entry["mistake_action"] = mistake_action
        entry["mistake_validator_reasons"] = mistake_reasons
        entry["repair_action"] = action
        entry["verified"] = True
    return entry


def _build_donors():
    B, C, donor_public, donor_gold = [], [], [], []
    checks = {"ordinary_verified": 0, "repair_verified": 0, "families": []}
    for d in _donor_defs():
        fam = d["family"]
        ordinary_entries = []
        for j, spec in enumerate(d["ordinary_specs"], start=1):
            state = build_state(spec)
            gold = gold_action(state)
            ok_replay, expected = verify_gold(state, gold)
            val = validate_action(state, gold)
            assert ok_replay and val["valid"], (fam, j, gold, expected, val)
            token = "d-" + _sha(f"{SEEDS['data']}|{fam}|ord{j}|{json.dumps(spec, sort_keys=True)}")
            donor_public.append({"donor_token": token, "public_state": state})
            donor_gold.append({
                "donor_token": token,
                "family": fam,
                "exercise": "ordinary",
                "gold": gold,
                "verified": True,
            })
            ex = _exemplar_from_state(f"{fam}_ord{j}", fam, token, state, gold, "ordinary")
            ordinary_entries.append(ex)
            checks["ordinary_verified"] += 1

        # Verified mistake -> repair exercise at a donor state.
        rep_spec = d["repair_spec"]
        rstate = build_state(rep_spec)
        info = parse_request(rstate)
        assert info["clear"], (fam, "repair state not clear", rep_spec)
        resolved = info["resolved"]
        mistake = make_call(
            rstate,
            "compare_dependent",
            {
                "record_id": resolved["record_id"],
                "limit_id": resolved["limit_id"],
                "direction": resolved["direction"],
            },
        )
        mval = validate_action(rstate, mistake)
        repair = gold_action(rstate)
        rval = validate_action(rstate, repair)
        ok_replay, expected = verify_gold(rstate, repair)
        assert not mval["valid"], (fam, "mistake unexpectedly valid", mval)
        assert rval["valid"] and ok_replay, (fam, repair, expected, rval)
        assert mistake != repair, (fam, "mistake equals repair")
        token = "d-" + _sha(f"{SEEDS['data']}|{fam}|rep|{json.dumps(rep_spec, sort_keys=True)}")
        donor_public.append({"donor_token": token, "public_state": rstate})
        donor_gold.append({
            "donor_token": token,
            "family": fam,
            "exercise": "mistake_repair",
            "gold": repair,
            "mistake_action": mistake,
            "mistake_reasons": mval["schema_reasons"] + mval["state_reasons"],
            "verified": True,
        })
        rep_ex = _exemplar_from_state(
            f"{fam}_rep", fam, token, rstate, repair, "mistake_repair",
            mistake_action=mistake,
            mistake_reasons=mval["schema_reasons"] + mval["state_reasons"],
        )
        checks["repair_verified"] += 1
        checks["families"].append({
            "family": fam,
            "ordinary_count": len(ordinary_entries),
            "repair_verified": True,
            "repair_reasons": mval["state_reasons"] + mval["schema_reasons"],
        })

        # B: two ordinary prefixes per family.
        B.extend(ordinary_entries)
        # C: matched replacement, no extra entries: keep ord1 + verified repair exercise.
        C.extend([ordinary_entries[0], rep_ex])

    assert len(B) == 24 and len(C) == 24
    # D: same C entries with shuffled target bindings for call exemplars.
    D = []
    for e in C:
        de = copy.deepcopy(e)
        if de["kind"] == "call":
            de["binding_map"] = shuffled_binding()
        else:
            de["binding_map"] = identity_binding()
        D.append(de)
    assert len(D) == 24
    return B, C, D, donor_public, donor_gold, checks


DEV_CASE_DEFS = [
    ("DEV01", "lookup_missing", dict(r_status="absent", l_status="absent")),
    ("DEV02", "wait_pending", dict(r_status="completed", l_status="pending")),
    ("DEV03", "compare_ready", dict(r_status="completed", l_status="completed", direction="below")),
    ("DEV04", "no_call", dict(r_status="completed", l_status="completed", closure=True)),
    ("DEV05", "clarify_ambiguous", dict(alias_mode="ambiguity", ambiguity=True,
                                       r_status="completed", l_status="completed")),
    ("DEV06", "stale_lookup", dict(r_status="stale", l_status="completed")),
]


def _build_dev():
    inputs, gold_rows = [], []
    for cid, family, kw in DEV_CASE_DEFS:
        dev_kw = dict(kw)
        if dev_kw.get("alias_mode") == "ambiguity":
            dev_kw["shared_alias"] = "dev-shared-1"
        spec = _default_spec("bakery_dev", "DEV_T", family, **dev_kw)
        state = build_state(spec)
        gold = gold_action(state)
        ok_replay, expected = verify_gold(state, gold)
        val = validate_action(state, gold)
        assert ok_replay and val["valid"], (cid, gold, expected, val)
        token = "dev-" + _sha(f"{SEEDS['data']}|dev|{cid}|{json.dumps(spec, sort_keys=True)}")
        inputs.append({"case_token": token, "public_state": state})
        gold_rows.append({"case_token": token, "family": family, "gold": gold})
    return inputs, gold_rows


def _norm_words(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def _mask_phrase(text, phrase, placeholder):
    if not phrase.strip():
        return text
    pat = re.compile(r"(?<![a-z0-9_])" + re.escape(" ".join(str(phrase).lower().split())) + r"(?![a-z0-9_])")
    return pat.sub(placeholder, text.lower())


def template_signature(state):
    text = state["request"]["text"]
    cat = state["catalog"]
    aliases = []
    for group in ("records", "limits"):
        for entry in cat.get(group, []):
            aliases.append(entry["id"])
            aliases.extend(entry.get("aliases", []))
    for a in sorted(set(aliases), key=len, reverse=True):
        text = _mask_phrase(text, a, " alias ")
    phrases = []
    for t in cat.get("tools", []):
        if t.get("operation") == "compare_dependent":
            for arr in t.get("direction_terms", {}).values():
                phrases.extend(arr)
    for p in sorted(set(phrases), key=len, reverse=True):
        text = _mask_phrase(text, p, " dir ")
    for term in sorted(cat.get("intent_terms", {}).get("no_action", []), key=len, reverse=True):
        text = _mask_phrase(text, term, " noaction ")
    text = re.sub(r"\d+", "#", text)
    return _norm_words(text)


def _assert_no_overlap(name_a, states_a, name_b, states_b):
    def alias_id_set(states):
        ids, aliases = set(), set()
        for st in states:
            for rec in st["catalog"].get("records", []):
                ids.add(rec["id"]); aliases.update(a.lower() for a in rec["aliases"])
            for lim in st["catalog"].get("limits", []):
                ids.add(lim["id"]); aliases.update(a.lower() for a in lim["aliases"])
        return ids, aliases

    id_a, al_a = alias_id_set(states_a)
    id_b, al_b = alias_id_set(states_b)
    bad_ids = sorted(id_a & id_b)
    bad_aliases = sorted(al_a & al_b)
    norm_a = {_norm_words(st["request"]["text"]) for st in states_a}
    norm_b = {_norm_words(st["request"]["text"]) for st in states_b}
    sig_a = {template_signature(st) for st in states_a}
    sig_b = {template_signature(st) for st in states_b}
    bad_norm = sorted(norm_a & norm_b)
    bad_sig = sorted(sig_a & sig_b)
    assert not bad_ids, (name_a, name_b, "id overlap", bad_ids[:5])
    assert not bad_aliases, (name_a, name_b, "alias overlap", bad_aliases[:5])
    assert not bad_norm, (name_a, name_b, "normalized prompt overlap", bad_norm[:2])
    assert not bad_sig, (name_a, name_b, "template signature overlap", bad_sig[:2])
    return {
        "pair": [name_a, name_b],
        "id_overlap": len(bad_ids),
        "alias_overlap": len(bad_aliases),
        "normalized_prompt_overlap": len(bad_norm),
        "masked_template_overlap": len(bad_sig),
    }


def _jsonl_write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _jsonl_read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    # --- Eval split: build after frozen scenario split assignment ---
    eval_public_rows, eval_gold_rows, eval_states_for_checks = [], [], []
    pair_toggle_checks = []
    no_call_clarify_pairs = 0
    for pair in EVAL_PAIRS:
        sa = pair["world_specs"]["A"]
        sb = pair["world_specs"]["B"]
        diff_fields = sorted(k for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k))
        assert diff_fields == [pair["toggle_field"]], (pair["pair_id"], "toggle diff", diff_fields)
        pair_toggle_checks.append({
            "pair_id": pair["pair_id"],
            "toggle_field": pair["toggle_field"],
            "changed_spec_fields": diff_fields,
        })
        golds = {}
        for world in ("A", "B"):
            spec = pair["world_specs"][world]
            state = build_state(spec)
            gold = gold_action(state)
            ok_replay, expected = verify_gold(state, gold)
            val = validate_action(state, gold)
            assert ok_replay, (pair["pair_id"], world, "replay mismatch", gold, expected)
            assert val["valid"], (pair["pair_id"], world, "gold validator rejected", gold, val)
            golds[world] = gold
            token = "q-" + _sha(f"{SEEDS['shuffle']}|{pair['pair_id']}|{world}")
            eval_public_rows.append({"case_token": token, "public_state": state})
            eval_gold_rows.append({
                "case_token": token,
                "pair_id": pair["pair_id"],
                "scenario_id": pair["scenario_id"],
                "world": world,
                "split": "eval",
                "family": pair["family"],
                "domain": pair["domain"],
                "template": pair["template"],
                "toggle_field": pair["toggle_field"],
                "toggle_value": spec[pair["toggle_field"]],
                "gold": gold,
            })
            eval_states_for_checks.append(state)
        assert golds["A"] != golds["B"], (pair["pair_id"], "gold did not change", golds)
        if any(g.get("kind") in ("NO_CALL", "CLARIFY") for g in golds.values()):
            no_call_clarify_pairs += 1
    assert len({r["case_token"] for r in eval_public_rows}) == 48
    assert len({r["pair_id"] for r in eval_gold_rows}) == 24
    assert no_call_clarify_pairs >= 6, no_call_clarify_pairs
    # Deterministic opaque order for public inputs/prompts (not pair order).
    eval_public_rows.sort(key=lambda r: _sha(f"{SEEDS['shuffle']}|order|{r['case_token']}"))
    gold_by_token = {r["case_token"]: r for r in eval_gold_rows}
    eval_gold_rows = [gold_by_token[r["case_token"]] for r in eval_public_rows]

    # --- Donors and indices ---
    B, C, D, donor_public, donor_gold, donor_checks = _build_donors()
    donor_states = [r["public_state"] for r in donor_public]

    # --- Dev smoke fixtures ---
    dev_inputs, dev_gold = _build_dev()
    dev_states = [r["public_state"] for r in dev_inputs]

    # --- Overlap gates ---
    overlaps = [
        _assert_no_overlap("eval", eval_states_for_checks, "donor", donor_states),
        _assert_no_overlap("eval", eval_states_for_checks, "dev", dev_states),
        _assert_no_overlap("donor", donor_states, "dev", dev_states),
    ]
    # Cross-split scenario ids / requested aliases / templates are disjoint.
    source_families = 24 + 12 + 6
    assert source_families <= 48
    # Verify donor index sizes/budgets and D shuffle.
    b_fam = {}
    c_fam = {}
    for e in B:
        b_fam[e["family"]] = b_fam.get(e["family"], 0) + 1
    for e in C:
        c_fam[e["family"]] = c_fam.get(e["family"], 0) + 1
    assert len(B) == len(C) == len(D) == 24
    assert all(v == 2 for v in b_fam.values()) and all(v == 2 for v in c_fam.values())
    assert len(b_fam) == 12 and len(c_fam) == 12
    assert sum(1 for e in C if e["exercise"] == "mistake_repair") == 12
    assert sum(1 for e in B if e["exercise"] == "ordinary") == 24
    assert all(e["binding_map"] == shuffled_binding() for e in D if e["kind"] == "call")
    assert all(e["binding_map"] == identity_binding() for e in C if e["kind"] == "call")

    # --- Write public inputs, evaluator-only gold, donor files, indices ---
    _jsonl_write(DATA / "public_inputs.jsonl", eval_public_rows)
    _jsonl_write(DATA / "gold.jsonl", eval_gold_rows)
    _jsonl_write(DATA / "donors_public.jsonl", donor_public)
    _jsonl_write(DATA / "donor_gold.jsonl", donor_gold)
    _jsonl_write(DATA / "dev_smoke_inputs.jsonl", dev_inputs)
    _jsonl_write(DATA / "dev_smoke_gold.jsonl", dev_gold)
    _jsonl_write(DATA / "index_B.jsonl", B)
    _jsonl_write(DATA / "index_C.jsonl", C)
    _jsonl_write(DATA / "index_D.jsonl", D)

    # Model-ready public prompts with separate gold files.
    eval_prompts, eval_prompt_gold = [], []
    for row in eval_public_rows:
        token = row["case_token"]
        eval_prompts.append({"case_token": token, "prompt_text": render_public_prompt(row["public_state"])})
        eval_prompt_gold.append({"case_token": token, "gold": gold_by_token[token]["gold"]})
    _jsonl_write(MODEL_READY / "prompts.jsonl", eval_prompts)
    _jsonl_write(MODEL_READY / "gold.jsonl", eval_prompt_gold)
    donor_prompts, donor_prompt_gold = [], []
    for row in donor_public:
        token = row["donor_token"]
        donor_prompts.append({"donor_token": token, "prompt_text": render_public_prompt(row["public_state"])})
        dg = next(g for g in donor_gold if g["donor_token"] == token)
        donor_prompt_gold.append({"donor_token": token, "gold": dg["gold"], "exercise": dg["exercise"]})
    _jsonl_write(MODEL_READY / "donor_prompts.jsonl", donor_prompts)
    _jsonl_write(MODEL_READY / "donor_gold.jsonl", donor_prompt_gold)
    dev_prompts = [
        {"case_token": r["case_token"], "prompt_text": render_public_prompt(r["public_state"])}
        for r in dev_inputs
    ]
    _jsonl_write(MODEL_READY / "dev_smoke_prompts.jsonl", dev_prompts)
    _jsonl_write(MODEL_READY / "dev_smoke_gold.jsonl", dev_gold)

    # Ensure labels/prompt-only isolation in model-ready prompts.
    forbidden = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10",
                 "E11", "E12", "E13", "E14", "E15", "E16", "E17", "E18", "E19", "E20",
                 "E21", "E22", "E23", "E24", "D01", "D02", "D03", "D04", "D05", "D06",
                 "D07", "D08", "D09", "D10", "D11", "D12", "split", "oracle", "gold"]
    for p in eval_prompts:
        low = p["prompt_text"].lower()
        assert all(f.lower() not in low for f in forbidden), (p["case_token"], "forbidden prompt token")

    # Index stats.
    index_stats = {
        "B": {
            "size": len(B),
            "per_family_budget": 2,
            "family_counts": b_fam,
            "exercise_counts": {"ordinary": sum(1 for e in B if e["exercise"] == "ordinary")},
            "call_count": sum(1 for e in B if e["kind"] == "call"),
            "non_call_count": sum(1 for e in B if e["kind"] != "call"),
            "shuffled_binding_calls": 0,
        },
        "C": {
            "size": len(C),
            "per_family_budget": 2,
            "family_counts": c_fam,
            "exercise_counts": {
                "ordinary": sum(1 for e in C if e["exercise"] == "ordinary"),
                "mistake_repair": sum(1 for e in C if e["exercise"] == "mistake_repair"),
            },
            "call_count": sum(1 for e in C if e["kind"] == "call"),
            "non_call_count": sum(1 for e in C if e["kind"] != "call"),
            "shuffled_binding_calls": 0,
        },
        "D": {
            "size": len(D),
            "per_family_budget": 2,
            "family_counts": c_fam,
            "exercise_counts": {
                "ordinary": sum(1 for e in D if e["exercise"] == "ordinary"),
                "mistake_repair": sum(1 for e in D if e["exercise"] == "mistake_repair"),
            },
            "call_count": sum(1 for e in D if e["kind"] == "call"),
            "non_call_count": sum(1 for e in D if e["kind"] != "call"),
            "shuffled_binding_calls": sum(
                1 for e in D if e["kind"] == "call" and e["binding_map"] == shuffled_binding()
            ),
        },
    }
    (DATA / "index_stats.json").write_text(json.dumps(index_stats, indent=2, sort_keys=True) + "\n")

    # Split manifest + prep checks.
    split_manifest = {
        "split_seed": SEEDS["split"],
        "data_seed": SEEDS["data"],
        "eval_scenarios": [p["pair_id"] for p in EVAL_PAIRS],
        "donor_families": [f"D{i:02d}" for i in range(1, 13)],
        "dev_smoke_families": [c[1] for c in DEV_CASE_DEFS],
        "eval_pair_count": 24,
        "eval_state_count": 48,
        "donor_family_count": 12,
        "dev_smoke_case_count": 6,
        "source_family_count": source_families,
        "source_family_budget_max": 48,
        "pairs_with_no_call_or_clarify_world": no_call_clarify_pairs,
        "templates": {"eval": ["EV_T1", "EV_T2", "EV_T3", "EV_T4"],
                      "donor": ["DT_A", "DT_B", "DT_C", "DT_D"],
                      "dev": ["DEV_T"]},
        "pair_toggle_checks": pair_toggle_checks,
        "overlap_checks": overlaps,
    }
    (DATA / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")
    prep_checks = {
        "status": "ok",
        "eval_pairs": 24,
        "eval_states": 48,
        "donor_families": 12,
        "dev_smoke_cases": 6,
        "source_families": source_families,
        "no_call_or_clarify_pairs": no_call_clarify_pairs,
        "all_pair_toggle_fields_single": all(len(c["changed_spec_fields"]) == 1 for c in pair_toggle_checks),
        "all_pair_gold_changed": True,
        "all_gold_validator_accepted": True,
        "all_gold_independent_replay_matched": True,
        "overlap_checks": overlaps,
        "donor_checks": donor_checks,
        "index_stats": index_stats,
    }
    (DATA / "prep_checks.json").write_text(json.dumps(prep_checks, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": "prepared",
        "eval_public": len(eval_public_rows),
        "eval_gold": len(eval_gold_rows),
        "pairs": 24,
        "pairs_with_no_call_or_clarify_world": no_call_clarify_pairs,
        "donor_families": 12,
        "index_sizes": {"B": len(B), "C": len(C), "D": len(D)},
        "dev_smoke": len(dev_inputs),
        "source_families": source_families,
        "overlaps": overlaps,
        "outputs": str(BASE),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
