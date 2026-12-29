"""Deterministic policies: constant, position, strong public rule, nearest-example B/C/D.

Imports only public runtime helpers. Never imports the oracle or reads even-role gold.
"""
from __future__ import annotations

from public import (
    bind_exemplar,
    extract_features,
    jaccard,
    latest_event,
    make_call,
    parse_request,
)


def rule_predict(state):
    """Strong hand-coded text+state rule using only public catalog, request and events."""
    info = parse_request(state)
    if info["closure"]:
        return {"kind": "NO_CALL"}
    if not info["clear"]:
        return {"kind": "CLARIFY"}
    resolved = info["resolved"]
    rec = resolved["record_id"]
    lim = resolved["limit_id"]
    st_r = latest_event(state, "record", rec)["status"]
    st_l = latest_event(state, "limit", lim)["status"]
    if st_r == "missing":
        return make_call(state, "lookup_primary", {"record_id": rec})
    if st_l == "missing":
        return make_call(state, "lookup_secondary", {"limit_id": lim})
    if st_r == "completed" and st_l == "completed":
        return make_call(
            state,
            "compare_dependent",
            {
                "record_id": rec,
                "limit_id": lim,
                "direction": resolved["direction"],
            },
        )
    if "pending" in (st_r, st_l):
        return {"kind": "WAIT"}
    # Defensive fallback: a clear request with unknown statuses cannot be actioned.
    return {"kind": "CLARIFY"}


def constant_wait_predict(state):
    return {"kind": "WAIT"}


def position_first_tool_predict(state):
    """Positional schema baseline: first listed tool, first catalog handles, direction above."""
    tools = state["catalog"].get("tools", [])
    if not tools:
        return {"kind": "WAIT"}
    tool = tools[0]
    recs = state["catalog"].get("records", [])
    lims = state["catalog"].get("limits", [])
    values = {
        "record_id": recs[0]["id"] if recs else None,
        "limit_id": lims[0]["id"] if lims else None,
        "direction": "above",
    }
    op = tool.get("operation")
    if op not in ("lookup_primary", "lookup_secondary", "compare_dependent"):
        return {"kind": "WAIT"}
    return make_call(state, op, values)


def nearest_predict(state, index, disabled=False, fallback_fn=rule_predict, k=1, log_top=3):
    """Transparent nearest-example policy with common binder and example-free fallback.

    Returns (action, meta). k is fixed at 1 in the frozen experiment. If k>1, uses
    similarity-weighted vote of bound actions with deterministic tie break.
    """
    meta = {
        "index_size": len(index) if index is not None else 0,
        "disabled": bool(disabled),
        "retrieved": [],
        "selected_exemplar_id": None,
        "fallback_used": False,
    }
    if disabled or not index:
        meta["fallback_used"] = True
        return fallback_fn(state), meta

    qfeats = extract_features(state)
    scored = []
    for e in index:
        s = jaccard(qfeats, e.get("features", []))
        scored.append((s, e))
    scored.sort(key=lambda pair: (-pair[0], pair[1].get("family", ""), pair[1].get("exemplar_id", "")))
    top = scored[: max(log_top, k)]
    meta["retrieved"] = [
        {
            "exemplar_id": e.get("exemplar_id"),
            "family": e.get("family"),
            "exercise": e.get("exercise"),
            "score": round(s, 8),
            "binding_map": e.get("binding_map"),
        }
        for s, e in top
    ]
    chosen = scored[0][1]
    meta["selected_exemplar_id"] = chosen.get("exemplar_id")
    if k == 1:
        action = bind_exemplar(chosen, state)
    else:
        # Weighted vote across top k bound actions; ties by best score then exemplar id.
        from collections import OrderedDict
        import json

        groups = OrderedDict()
        for rank, (s, e) in enumerate(scored[:k]):
            a = bind_exemplar(e, state)
            key = json.dumps(a, sort_keys=True, separators=(",", ":"))
            if key not in groups:
                groups[key] = {"action": a, "weight": 0.0, "max_score": -1.0, "best_key": None}
            groups[key]["weight"] += s if s > 0 else 1e-9
            groups[key]["max_score"] = max(groups[key]["max_score"], s)
            cand_key = (-s, e.get("family", ""), e.get("exemplar_id", ""))
            if groups[key]["best_key"] is None or cand_key < groups[key]["best_key"]:
                groups[key]["best_key"] = cand_key
        best = sorted(
            groups.values(),
            key=lambda g: (-g["weight"], -g["max_score"], g["best_key"]),
        )[0]
        action = best["action"]
    return action, meta
