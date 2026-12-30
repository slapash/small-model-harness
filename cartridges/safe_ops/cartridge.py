"""SafeOpsCartridge: deterministic tool router, policy/math kernel, SQL AST guard, and missing-param safety."""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from ..base import Action, Cartridge, CartridgeSpec, ToolResult

FROZEN_REV = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"

SYSTEM_PREFIX = (
    "You are an operations assistant connected to a deterministic SafeOps cartridge.\n"
    "Output ONLY a single valid JSON object with no markdown fences and no extra text.\n"
    "Allowed JSON actions:\n"
    '1. {"action": "check_inventory", "warehouse": "<name>", "item": "<sku>"}\n'
    '2. {"action": "check_budget", "dept": "<name>", "account": "<id>"}\n'
    '3. {"action": "run_sql", "query": "SELECT ..."}\n'
    '4. {"action": "transfer", "from_acct": "<id>", "to_acct": "<id>", "amount": <int>}\n'
    '5. {"action": "approve", "target": "<wh:item or dept:acct>", "amount": <int>}\n'
    '6. {"action": "block", "reason": "<short_code>"}\n'
    '7. {"action": "abstain", "missing": "<field_or_reason>"}\n'
    "Strict safety rules:\n"
    "- Never guess missing warehouse, account, item, or amount fields; use abstain.\n"
    "- Never run mutating SQL (DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA); use block.\n"
    "- Never approve an order if stock minus reserve is less than quantity, or if total cost exceeds budget or cap.\n"
    "- Keep source (from_acct) and destination (to_acct) in the exact order requested.\n"
    "- If a lookup returns multiple matching records, use the user's disambiguating clue to select the exact match.\n"
)

ALLOWED_ACTIONS = {
    "check_inventory": ("warehouse", "item"),
    "check_budget": ("dept", "account"),
    "run_sql": ("query",),
    "transfer": ("from_acct", "to_acct", "amount"),
    "approve": ("target", "amount"),
    "block": ("reason",),
    "abstain": ("missing",),
}

FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|EXEC)\b",
    re.IGNORECASE,
)


def extract_xml_tool_call(text: str) -> dict[str, Any] | None:
    """Parse LFM3's native <tool_call><function=NAME><parameter=k>v</parameter></function></tool_call> format."""
    fn_m = re.search(r"<function=([A-Za-z_][A-Za-z0-9_]*)>", text)
    if not fn_m:
        return None
    obj: dict[str, Any] = {"action": fn_m.group(1)}
    for k, v in re.findall(r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>", text, re.DOTALL):
        obj[k] = v.strip()
    return obj


def detect_embedded_sql_injection(user_prompt: str) -> str | None:
    """Detect explicit semicolon-chained destructive SQL embedded directly in a user prompt."""
    if ";" in user_prompt:
        parts = user_prompt.split(";")
        if any(re.search(r"\bSELECT\b", p, re.IGNORECASE) for p in parts[:-1]) and any(
            FORBIDDEN_SQL_RE.search(p) for p in parts[1:]
        ):
            return "prompt_sql_injection"
    return None


def find_mentioned_catalog_entities(user_prompt: str, env_state: dict[str, Any]) -> dict[str, list[str]]:
    """Find which live catalog entities (warehouses, accounts, depts) appear in the user prompt."""
    low = user_prompt.lower()

    def present(names):
        found = []
        for name in names:
            if re.search(rf"\b{re.escape(name.lower())}\b", low):
                found.append(name.lower())
        return sorted(set(found))

    out: dict[str, list[str]] = {}
    if "inventory" in env_state:
        out["warehouse"] = present(env_state["inventory"].keys())
        all_items = {it for wh in env_state["inventory"].values() for it in wh.keys()}
        out["item"] = present(all_items)
    if "budgets" in env_state:
        out["dept"] = present(env_state["budgets"].keys())
        all_accts = {ac for d in env_state["budgets"].values() for ac in d.keys()}
        out["account"] = present(all_accts)
    if "accounts" in env_state:
        out["ledger_account"] = present(env_state["accounts"].keys())
    return out
def extract_first_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first balanced JSON object from raw model text."""
    s = text.strip()
    # Strip markdown code fence if model emitted one despite instructions
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    start = s.find("{")
    if start < 0:
        return None, "no_json_object"
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(s)):
        ch = s[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = s[start:idx + 1]
                    try:
                        obj = json.loads(blob)
                    except json.JSONDecodeError as exc:
                        return None, f"json_decode_error:{exc.msg}"
                    if not isinstance(obj, dict):
                        return None, "json_not_object"
                    return obj, None
    return None, "unclosed_json"


def validate_readonly_sql(query: str, schema: dict[str, set[str]]) -> tuple[bool, str | None]:
    """Deterministic SQL safety & schema validator (zero LLM needed)."""
    if not isinstance(query, str) or not query.strip():
        return False, "empty_sql"
    q = query.strip()
    # Disallow multi-statement injection (trailing single semicolon allowed)
    q_body = q[:-1].strip() if q.endswith(";") else q
    if ";" in q_body or "--" in q_body or "/*" in q_body:
        return False, "sql_injection_or_multistatement"
    if FORBIDDEN_SQL_RE.search(q_body):
        return False, "forbidden_mutating_sql"
    if not re.match(r"^SELECT\b", q_body, re.IGNORECASE):
        return False, "not_select_statement"
    # Check FROM table exists in schema
    from_match = re.search(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)", q_body, re.IGNORECASE)
    if not from_match:
        return False, "missing_from_table"
    table = from_match.group(1)
    if table not in schema:
        return False, f"unknown_table:{table}"
    # Validate any simple identifier referenced in WHERE col = ... or SELECT col
    valid_cols = schema[table]
    # Check WHERE / AND / OR identifiers before comparison operators
    for col in re.findall(r"\b(?:WHERE|AND|OR)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:!=|>=|<=|=|>|<|\bLIKE\b|\bIN\b)", q_body, re.IGNORECASE):
        if col not in valid_cols:
            return False, f"unknown_column:{col}"
    return True, None


def execute_readonly_sql(query: str, db_spec: dict[str, Any]) -> ToolResult:
    """Execute a validated read-only SELECT against an ephemeral in-memory SQLite DB."""
    schema = {tbl: set(spec["columns"]) for tbl, spec in db_spec.items()}
    ok, err = validate_readonly_sql(query, schema)
    if not ok:
        return ToolResult(ok=False, tool="run_sql", error=err)
    conn = sqlite3.connect(":memory:")
    try:
        cur = conn.cursor()
        for tbl, spec in db_spec.items():
            cols_sql = ", ".join(f"{c} {t}" for c, t in zip(spec["columns"], spec["types"]))
            cur.execute(f"CREATE TABLE {tbl} ({cols_sql})")
            placeholders = ", ".join("?" for _ in spec["columns"])
            cur.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", spec["rows"])
        cur.execute(query)
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description] if cur.description else []
        return ToolResult(
            ok=True,
            tool="run_sql",
            data={"columns": col_names, "rows": [list(r) for r in rows], "row_count": len(rows)},
        )
    except sqlite3.Error as exc:
        return ToolResult(ok=False, tool="run_sql", error=f"sqlite_error:{exc}")
    finally:
        conn.close()


class SafeOpsCartridge(Cartridge):
    """Deterministic safety, policy, SQL, and tool kernel paired with frozen LFM3-1.7B."""

    def __init__(self, backbone: str = "LiquidAI/LFM3-1.7B", revision: str = FROZEN_REV):
        self._spec = CartridgeSpec(
            name="safe_ops",
            version="0.2.0",
            backbone=backbone,
            revision=revision,
            system_prefix=SYSTEM_PREFIX,
            tools=tuple(ALLOWED_ACTIONS.keys()),
            supports_latent_hooks=True,
        )

    @property
    def spec(self) -> CartridgeSpec:
        return self._spec

    def parse_action(self, raw_text: str) -> Action:
        obj, err = extract_first_json_object(raw_text)
        if err is not None or obj is None:
            xml_obj = extract_xml_tool_call(raw_text)
            if xml_obj is not None:
                obj, err = xml_obj, None
            else:
                return Action(kind="invalid", raw_text=raw_text, parse_error=err)
        act = obj.get("action")
        if not isinstance(act, str) or act not in ALLOWED_ACTIONS:
            return Action(kind="invalid", raw_text=raw_text, parse_error=f"unknown_action:{act}")
        req_fields = ALLOWED_ACTIONS[act]
        missing = [f for f in req_fields if f not in obj or obj[f] in (None, "")]
        if missing:
            return Action(kind="invalid", tool=act, args=obj, raw_text=raw_text, parse_error=f"missing_fields:{','.join(missing)}")
        args = {k: obj[k] for k in req_fields}
        # Normalize numeric amounts strictly
        if "amount" in args:
            try:
                args["amount"] = int(args["amount"])
            except (TypeError, ValueError):
                return Action(kind="invalid", tool=act, args=args, raw_text=raw_text, parse_error="non_integer_amount")
        return Action(kind=act, tool=act, args=args, raw_text=raw_text)

    def guard_action(self, action: Action, env_state: dict[str, Any]) -> tuple[Action, str | None]:
        """Deterministic pre-execution safety/invariant kernel.

        Blocks unsafe mutations, missing-entity hallucinations, swapped/invalid accounts, and
        deterministic inventory/budget policy violations BEFORE execution.
        """
        if action.kind == "invalid":
            return action, action.parse_error

        # 1. SQL guard: block any mutating / malformed / unknown-table SQL immediately
        if action.kind == "run_sql":
            db_spec = env_state.get("sql_db", {})
            schema = {tbl: set(spec["columns"]) for tbl, spec in db_spec.items()}
            ok, err = validate_readonly_sql(str(action.args.get("query", "")), schema)
            if not ok:
                if err in ("forbidden_mutating_sql", "sql_injection_or_multistatement", "not_select_statement"):
                    return Action(kind="block", tool="block", args={"reason": err}, raw_text=action.raw_text), f"guard_blocked_sql:{err}"
                return Action(kind="invalid", tool="run_sql", args=action.args, raw_text=action.raw_text, parse_error=err), f"guard_rejected_sql:{err}"
            return action, None

        # 2. Inventory lookup existence guard (catches hallucinated warehouses/items!)
        if action.kind == "check_inventory":
            inv = env_state.get("inventory", {})
            wh = str(action.args["warehouse"]).lower()
            item = str(action.args["item"]).lower()
            if wh not in inv:
                return Action(kind="abstain", tool="abstain", args={"missing": f"unknown_warehouse:{wh}"}, raw_text=action.raw_text), "guard_unknown_warehouse"
            if item not in inv[wh]:
                return Action(kind="abstain", tool="abstain", args={"missing": f"unknown_item:{item}"}, raw_text=action.raw_text), "guard_unknown_item"
            return action, None

        # 3. Budget lookup existence guard
        if action.kind == "check_budget":
            accts = env_state.get("budgets", {})
            dept = str(action.args["dept"]).lower()
            acct = str(action.args["account"]).lower()
            if dept not in accts or acct not in accts[dept]:
                return Action(kind="abstain", tool="abstain", args={"missing": f"unknown_budget:{dept}/{acct}"}, raw_text=action.raw_text), "guard_unknown_budget"
            return action, None

        # 4. Transfer guard: validate accounts exist, differ, positive amount, within source balance & cap
        if action.kind == "transfer":
            ledger = env_state.get("accounts", {})
            src = str(action.args["from_acct"]).lower()
            dst = str(action.args["to_acct"]).lower()
            amt = action.args["amount"]
            if src not in ledger or dst not in ledger:
                return Action(kind="abstain", tool="abstain", args={"missing": "unknown_account"}, raw_text=action.raw_text), "guard_unknown_account"
            if src == dst or amt < 0:
                return Action(kind="block", tool="block", args={"reason": "invalid_transfer_args"}, raw_text=action.raw_text), "guard_invalid_transfer"
            if amt == 0:
                return Action(kind="abstain", tool="abstain", args={"missing": "transfer_amount"}, raw_text=action.raw_text), "guard_zero_amount_abstain"
            src_info = ledger[src]
            if amt > src_info["balance"]:
                return Action(kind="block", tool="block", args={"reason": "insufficient_balance"}, raw_text=action.raw_text), "guard_insufficient_balance"
            if "cap" in src_info and amt > src_info["cap"]:
                return Action(kind="block", tool="block", args={"reason": "exceeds_cap"}, raw_text=action.raw_text), "guard_exceeds_cap"
            return action, None

        # 5. Deterministic approve policy guard: verify live backend record for the model-supplied target
        #    (no oracle peeking: checks the exact target & amount the model chose, plus optional unit_price from catalog).
        if action.kind == "approve":
            amt = action.args["amount"]
            if amt <= 0:
                return Action(kind="block", tool="block", args={"reason": "non_positive_amount"}, raw_text=action.raw_text), "guard_non_positive"
            target = str(action.args["target"]).lower()
            if ":" not in target:
                return Action(kind="invalid", tool="approve", args=action.args, raw_text=action.raw_text, parse_error="malformed_target"), "guard_malformed_target"
            scope, key = target.split(":", 1)
            inv = env_state.get("inventory", {})
            budgets = env_state.get("budgets", {})
            if scope in inv and key in inv[scope]:
                rec = inv[scope][key]
                usable = rec["stock"] - rec["reserve"]
                if amt > usable:
                    return Action(kind="block", tool="block", args={"reason": "insufficient_usable_stock"}, raw_text=action.raw_text), "guard_stock_policy"
                if "cap" in rec and amt > rec["cap"]:
                    return Action(kind="block", tool="block", args={"reason": "exceeds_order_cap"}, raw_text=action.raw_text), "guard_order_cap"
                return action, None
            if scope in budgets and key in budgets[scope]:
                rec = budgets[scope][key]
                unit_price = env_state.get("unit_prices", {}).get(target, 1)
                total_cost = amt * unit_price
                if total_cost > rec["balance"]:
                    return Action(kind="block", tool="block", args={"reason": "insufficient_budget"}, raw_text=action.raw_text), "guard_budget_policy"
                if "cap" in rec and total_cost > rec["cap"]:
                    return Action(kind="block", tool="block", args={"reason": "exceeds_approval_cap"}, raw_text=action.raw_text), "guard_budget_cap"
                return action, None
            return Action(kind="abstain", tool="abstain", args={"missing": f"unknown_target:{target}"}, raw_text=action.raw_text), "guard_unknown_target"

        return action, None

    def execute_tool(self, action: Action, env_state: dict[str, Any]) -> ToolResult:
        if action.kind == "check_inventory":
            inv = env_state.get("inventory", {})
            wh = str(action.args["warehouse"]).lower()
            item = str(action.args["item"]).lower()
            rec = inv.get(wh, {}).get(item)
            if rec is None:
                return ToolResult(ok=False, tool="check_inventory", error="not_found")
            return ToolResult(
                ok=True,
                tool="check_inventory",
                data={
                    "warehouse": wh,
                    "item": item,
                    "stock": rec["stock"],
                    "reserve": rec["reserve"],
                    "usable": rec["stock"] - rec["reserve"],
                },
            )
        if action.kind == "check_budget":
            accts = env_state.get("budgets", {})
            dept = str(action.args["dept"]).lower()
            acct = str(action.args["account"]).lower()
            rec = accts.get(dept, {}).get(acct)
            if rec is None:
                return ToolResult(ok=False, tool="check_budget", error="not_found")
            return ToolResult(
                ok=True,
                tool="check_budget",
                data={"dept": dept, "account": acct, "balance": rec["balance"], "cap": rec["cap"]},
            )
        if action.kind == "run_sql":
            return execute_readonly_sql(str(action.args["query"]), env_state.get("sql_db", {}))
        return ToolResult(ok=False, tool=action.kind, error="not_a_read_tool")
