"""Evaluator-only oracle. Never imported by runtime policies."""
from __future__ import annotations

from public import latest_event, make_call, parse_request


def gold_action(state):
    info = parse_request(state)
    if info["closure"]:
        return {"kind": "NO_CALL"}
    if not info["clear"]:
        return {"kind": "CLARIFY"}
    resolved = info["resolved"]
    rec_id = resolved["record_id"]
    lim_id = resolved["limit_id"]
    rec_status = latest_event(state, "record", rec_id)["status"]
    lim_status = latest_event(state, "limit", lim_id)["status"]
    # Public tie policy: record-role missing lookup beats limit-role missing lookup.
    if rec_status == "missing":
        return make_call(state, "lookup_primary", {"record_id": rec_id})
    if lim_status == "missing":
        return make_call(state, "lookup_secondary", {"limit_id": lim_id})
    if rec_status == "completed" and lim_status == "completed":
        return make_call(
            state,
            "compare_dependent",
            {
                "record_id": rec_id,
                "limit_id": lim_id,
                "direction": resolved["direction"],
            },
        )
    if "pending" in (rec_status, lim_status):
        return {"kind": "WAIT"}
    return {"kind": "CLARIFY"}
