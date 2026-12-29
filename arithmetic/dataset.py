"""B3 Math Dataset: 12 independent pairs (24 questions), fixed separate donor bank (B/C/D),
disjoint smoke set, independent exact arithmetic verifier, and honest cheap baselines.

All answers are exact integers verified independently by Python integer arithmetic.
Evaluator-only keys are exported separately from model-visible question inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

SYSTEM_PROMPT = (
    "You solve everyday multistep math problems carefully. "
    "Show brief step-by-step arithmetic, then end with exactly one final line:\n"
    "FINAL: <integer>\n"
    "Do not write anything after the FINAL line."
)

NEUTRAL_REVIEW_TEMPLATE = (
    "Review your previous solution carefully for any arithmetic, unit conversion, "
    "rounding, or order-of-operations mistakes. Recompute from scratch if needed, "
    "and end with exactly one final line:\n"
    "FINAL: <integer>\n"
    "Do not write anything after the FINAL line.\n\n"
    "Original problem:\n{question}\n\n"
    "Previous response:\n{prev_response}"
)


# ---------------------------------------------------------------------------
# Fixed Separate Donor Bank (4 donors, completely disjoint from eval & smoke)
# ---------------------------------------------------------------------------
def build_donors() -> List[dict]:
    """Each donor has:
    - question, answer (exact int)
    - clean_solution (for Arm B)
    - repair_solution (for Arm C: local error -> explanation -> correction; Donor 4 stays clean so C replaces part of B)
    - bad_answer (for verification that the local error really produces a different wrong integer)
    """
    # Donor 1: unit conversion + ceiling packs (3 meters = 300 cm, strips of 40 cm -> ceil(300/40) = 8; bad: floor = 7)
    d1_ans = math.ceil((3 * 100) / 40)
    d1_bad = (3 * 100) // 40
    assert d1_ans == 8 and d1_bad == 7

    # Donor 2: capacity with per-box reserve (5 boxes, capacity 14 each, reserve 2 per box -> 5*(14-2) = 60; bad: 5*14 - 2 = 68)
    d2_ans = 5 * (14 - 2)
    d2_bad = 5 * 14 - 2
    assert d2_ans == 60 and d2_bad == 68

    # Donor 3: running total order of operations (start 18, double first then subtract 6 -> 18*2 - 6 = 30; bad: (18-6)*2 = 24)
    d3_ans = 18 * 2 - 6
    d3_bad = (18 - 6) * 2
    assert d3_ans == 30 and d3_bad == 24

    # Donor 4: unit conversion + floor full bags (2 kg = 2000 g, bags of 350 g -> 2000 // 350 = 5)
    d4_ans = (2 * 1000) // 350
    assert d4_ans == 5

    return [
        {
            "donor_id": "donor_1",
            "family": "unit_packs",
            "question": "A tailor needs 3 meters of trim sold only in 40 cm rolls. What is the minimum number of whole rolls to buy?",
            "answer": d1_ans,
            "bad_answer": d1_bad,
            "clean_solution": (
                "Convert 3 meters to centimeters: 3 * 100 = 300 cm.\n"
                "Each roll has 40 cm. Divide: 300 / 40 = 7.5 rolls.\n"
                "Since 7 rolls give only 280 cm, round up to cover all 300 cm: 8 rolls.\n"
                "FINAL: 8"
            ),
            "repair_solution": (
                "Convert 3 meters to centimeters: 3 * 100 = 300 cm.\n"
                "Wrong step: 300 // 40 = 7 rolls.\n"
                "Correction: 7 rolls give only 280 cm, which is short of 300 cm; buying enough requires rounding up to 8.\n"
                "FINAL: 8"
            ),
        },
        {
            "donor_id": "donor_2",
            "family": "capacity_reserve",
            "question": "A bakery has 5 trays, each holding 14 loaves, and keeps 2 spaces free on every tray for cooling. How many loaves can be placed?",
            "answer": d2_ans,
            "bad_answer": d2_bad,
            "clean_solution": (
                "Usable spaces per tray: 14 - 2 = 12 loaves.\n"
                "Multiply across all 5 trays: 5 * 12 = 60 loaves.\n"
                "Check: 5 * 14 = 70 total spaces minus 5 * 2 = 10 reserved spaces equals 60.\n"
                "FINAL: 60"
            ),
            "repair_solution": (
                "Wrong step: 5 * 14 - 2 = 68 loaves.\n"
                "Correction: 2 spaces are reserved on EVERY tray, not just once total, so usable capacity is 5 * (14 - 2) = 60.\n"
                "FINAL: 60"
            ),
        },
        {
            "donor_id": "donor_3",
            "family": "running_total",
            "question": "A player starts with 18 tokens, doubles the count, and then spends 6 tokens. How many tokens remain?",
            "answer": d3_ans,
            "bad_answer": d3_bad,
            "clean_solution": (
                "Start with 18 tokens.\n"
                "First double the count: 18 * 2 = 36 tokens.\n"
                "Then spend 6 tokens: 36 - 6 = 30 tokens.\n"
                "FINAL: 30"
            ),
            "repair_solution": (
                "Wrong step: (18 - 6) * 2 = 24 tokens.\n"
                "Correction: doubling happens BEFORE spending 6, so compute 18 * 2 = 36 first, then 36 - 6 = 30.\n"
                "FINAL: 30"
            ),
        },
        {
            "donor_id": "donor_4",
            "family": "unit_packs",
            "question": "A roaster has 2 kg of beans and fills complete 350 g bags. How many full bags can be filled?",
            "answer": d4_ans,
            "bad_answer": None,
            "clean_solution": (
                "Convert 2 kg to grams: 2 * 1000 = 2000 g.\n"
                "Divide by 350 g per bag: 2000 / 350 = 5 remainder 250 g.\n"
                "Only complete bags count, so 5 full bags.\n"
                "FINAL: 5"
            ),
            "repair_solution": (
                "Convert 2 kg to grams: 2 * 1000 = 2000 g.\n"
                "Divide by 350 g per bag: 2000 / 350 = 5 remainder 250 g.\n"
                "Only complete bags count, so 5 full bags.\n"
                "FINAL: 5"
            ),
        },
    ]


def build_arm_prefix(arm: str, donors: List[dict]) -> str:
    """Build the shared few-shot prefix for B (clean), C (verified repair), or D (permuted incompatible repairs)."""
    if arm == "A":
        return ""
    blocks = []
    if arm == "B":
        for d in donors:
            blocks.append(f"Example:\nProblem: {d['question']}\nSolution:\n{d['clean_solution']}")
    elif arm == "C":
        for d in donors:
            blocks.append(f"Example:\nProblem: {d['question']}\nSolution:\n{d['repair_solution']}")
    elif arm == "D":
        # Cyclically permute repair blocks across incompatible donors 0, 1, 2 (leaving donor 3 clean, matching C length!)
        perm = [1, 2, 0, 3]
        for i, d in enumerate(donors):
            src = donors[perm[i]]
            blocks.append(f"Example:\nProblem: {d['question']}\nSolution:\n{src['repair_solution']}")
    else:
        raise ValueError(f"Unsupported prefix arm: {arm}")
    return "\n\n".join(blocks) + "\n\nNow solve this new problem:\n"


# ---------------------------------------------------------------------------
# 12 Independent Evaluation Pairs (24 Questions) — Split by Scenario First
# ---------------------------------------------------------------------------
def build_eval_pairs() -> List[dict]:
    """12 independent scenario pairs (24 questions):
    - 4 unit_packs pairs (fixed numbers, ceiling needed vs floor complete)
    - 4 capacity_reserve pairs (fixed numbers, reserve per unit vs reserve once overall)
    - 2 running_order pairs (fixed numbers, multiply/halve before vs after fixed add/sub)
    - 2 heldout_comp_total_pack pairs (NOVEL composition absent from donors: running total order + floor/ceil packing)
    """
    pairs = []

    # --- Family 1: unit_packs (4 pairs) ---
    pairs.append({
        "pair_id": "P01", "family": "unit_packs", "composition": "unit_conv_pack",
        "w0": {
            "question": "A gardener needs 4 meters of edging sold in 65 cm strips. What is the smallest number of whole strips needed to cover the full 4 meters?",
            "answer": math.ceil((4 * 100) / 65),  # ceil(400/65) = 7
        },
        "w1": {
            "question": "A gardener has 4 meters of edging and cuts complete 65 cm strips from it. How many full strips can be cut?",
            "answer": (4 * 100) // 65,            # floor(400/65) = 6
        },
    })
    pairs.append({
        "pair_id": "P02", "family": "unit_packs", "composition": "unit_conv_pack",
        "w0": {
            "question": "A clinic must bottle 3 liters of saline into 420 mL flasks so none is left over. How many flasks are required?",
            "answer": math.ceil((3 * 1000) / 420),  # ceil(3000/420) = 8
        },
        "w1": {
            "question": "A clinic has 3 liters of saline and fills complete 420 mL flasks. How many completely full flasks can it fill?",
            "answer": (3 * 1000) // 420,            # floor(3000/420) = 7
        },
    })
    pairs.append({
        "pair_id": "P03", "family": "unit_packs", "composition": "unit_conv_pack",
        "w0": {
            "question": "A kitchen needs 5 kg of flour packed in 750 g pouches. What is the fewest whole pouches to buy to have at least 5 kg?",
            "answer": math.ceil((5 * 1000) / 750),  # ceil(5000/750) = 7
        },
        "w1": {
            "question": "A kitchen has 5 kg of flour and portions it into full 750 g pouches. How many complete pouches can be filled?",
            "answer": (5 * 1000) // 750,            # floor(5000/750) = 6
        },
    })
    pairs.append({
        "pair_id": "P04", "family": "unit_packs", "composition": "unit_conv_pack",
        "w0": {
            "question": "A workshop runs for 3 hours and uses 35-minute sessions. How many sessions must be scheduled to cover at least all 3 hours?",
            "answer": math.ceil((3 * 60) / 35),   # ceil(180/35) = 6
        },
        "w1": {
            "question": "A workshop runs for 3 hours and fits complete 35-minute sessions inside that time. How many full sessions fit?",
            "answer": (3 * 60) // 35,             # floor(180/35) = 5
        },
    })

    # --- Family 2: capacity_reserve (4 pairs) ---
    pairs.append({
        "pair_id": "P05", "family": "capacity_reserve", "composition": "cap_reserve",
        "w0": {
            "question": "A fleet has 6 vans, each with 15 seats, and keeps 2 seats empty in every van for equipment. How many passengers can ride?",
            "answer": 6 * (15 - 2),   # 78
        },
        "w1": {
            "question": "A fleet has 6 vans, each with 15 seats, and keeps 2 seats empty across the entire fleet combined for equipment. How many passengers can ride?",
            "answer": 6 * 15 - 2,     # 88
        },
    })
    pairs.append({
        "pair_id": "P06", "family": "capacity_reserve", "composition": "cap_reserve",
        "w0": {
            "question": "A data center has 7 racks, each with 24 slots, and reserves 3 slots per rack for cooling airflow. How many usable slots are available?",
            "answer": 7 * (24 - 3),   # 147
        },
        "w1": {
            "question": "A data center has 7 racks, each with 24 slots, and reserves 3 slots in total across all racks combined for a spare switch. How many usable slots are available?",
            "answer": 7 * 24 - 3,     # 165
        },
    })
    pairs.append({
        "pair_id": "P07", "family": "capacity_reserve", "composition": "cap_reserve",
        "w0": {
            "question": "A library sets up 8 shelves holding 30 books each, leaving 4 spots empty on every shelf for new arrivals. How many books fit?",
            "answer": 8 * (30 - 4),   # 208
        },
        "w1": {
            "question": "A library sets up 8 shelves holding 30 books each, leaving 4 spots empty overall across the whole set of shelves. How many books fit?",
            "answer": 8 * 30 - 4,     # 236
        },
    })
    pairs.append({
        "pair_id": "P08", "family": "capacity_reserve", "composition": "cap_reserve",
        "w0": {
            "question": "A ferry loads 4 decks of 22 cars each, keeping 3 spaces free on each deck for emergency vehicles. How many regular cars can board?",
            "answer": 4 * (22 - 3),   # 76
        },
        "w1": {
            "question": "A ferry loads 4 decks of 22 cars each, keeping 3 spaces free across all decks combined for emergency vehicles. How many regular cars can board?",
            "answer": 4 * 22 - 3,     # 85
        },
    })

    # --- Family 3a: running_order (2 pairs) ---
    pairs.append({
        "pair_id": "P09", "family": "running_order", "composition": "running_total_order",
        "w0": {
            "question": "A warehouse starts with 40 crates, ships out 12 crates, and then doubles the remaining stock. How many crates are there now?",
            "answer": (40 - 12) * 2,  # 56
        },
        "w1": {
            "question": "A warehouse starts with 40 crates, doubles the stock first, and then ships out 12 crates. How many crates are there now?",
            "answer": 40 * 2 - 12,    # 68
        },
    })
    pairs.append({
        "pair_id": "P10", "family": "running_order", "composition": "running_total_order",
        "w0": {
            "question": "A club starts with 24 dollars, receives 10 dollars in dues, and then triples the total balance. What is the new balance in dollars?",
            "answer": (24 + 10) * 3,  # 102
        },
        "w1": {
            "question": "A club starts with 24 dollars, triples that balance first, and then receives 10 dollars in dues. What is the new balance in dollars?",
            "answer": 24 * 3 + 10,    # 82
        },
    })

    # --- Family 3b: heldout_comp_total_pack (2 pairs — NOVEL composition ABSENT from all donors!) ---
    pairs.append({
        "pair_id": "P11", "family": "heldout_comp_total_pack", "composition": "running_total_plus_packing",
        "w0": {
            "question": "An orchard starts with 50 apples, discards 14 bruised apples, doubles what remains with a second harvest, and packs complete boxes of 10 apples. How many full boxes are packed?",
            "answer": ((50 - 14) * 2) // 10,  # 72 // 10 = 7
        },
        "w1": {
            "question": "An orchard starts with 50 apples, doubles the batch first with a second harvest, discards 14 bruised apples, and packs complete boxes of 10 apples. How many full boxes are packed?",
            "answer": (50 * 2 - 14) // 10,    # 86 // 10 = 8
        },
    })
    pairs.append({
        "pair_id": "P12", "family": "heldout_comp_total_pack", "composition": "running_total_plus_packing",
        "w0": {
            "question": "A studio starts with 36 posters, adds 12 bonus prints, splits the whole pile in half between two shops, and needs tubes holding 7 posters each to ship one shop's share. What is the minimum number of tubes for one shop?",
            "answer": math.ceil(((36 + 12) // 2) / 7),  # ceil(24/7) = 4
        },
        "w1": {
            "question": "A studio starts with 36 posters, splits the pile in half between two shops first, adds 12 bonus prints to one shop's share, and needs tubes holding 7 posters each to ship that shop's share. What is the minimum number of tubes for that shop?",
            "answer": math.ceil((36 // 2 + 12) / 7),    # ceil(30/7) = 5
        },
    })

    return pairs


def build_smoke_questions() -> List[dict]:
    """3 completely disjoint smoke questions (never overlap with donors or eval pairs)."""
    return [
        {"case_id": "smoke_0", "question": "A runner drinks 2 liters of water from 600 mL bottles. How many complete bottles can be filled?", "answer": 2000 // 600},
        {"case_id": "smoke_1", "question": "A bus company has 3 buses with 20 seats each and reserves 1 seat on every bus for a guide. How many seats are left?", "answer": 3 * (20 - 1)},
        {"case_id": "smoke_2", "question": "A jar has 10 marbles, doubles to twice as many, and then loses 4 marbles. How many marbles remain?", "answer": 10 * 2 - 4},
    ]


def flatten_eval_questions(pairs: List[dict]) -> Tuple[List[dict], Dict[str, dict]]:
    """Split into model-visible questions (NO answers) and evaluator-only keys."""
    questions = []
    keys = {}
    for p in pairs:
        for wi in ("w0", "w1"):
            cid = f"{p['pair_id']}_{wi}"
            questions.append({
                "case_id": cid,
                "pair_id": p["pair_id"],
                "world": wi,
                "family": p["family"],
                "composition": p["composition"],
                "question": p[wi]["question"],
            })
            keys[cid] = {
                "case_id": cid,
                "pair_id": p["pair_id"],
                "world": wi,
                "family": p["family"],
                "composition": p["composition"],
                "answer": int(p[wi]["answer"]),
            }
    return questions, keys


# ---------------------------------------------------------------------------
# Honest Cheap Baselines (read ONLY question text, zero generator metadata!)
# ---------------------------------------------------------------------------
def cheap_text_number_rule(question: str) -> int:
    """Honest simple text/number heuristic using ONLY the raw question string.
    Extracts integers and applies basic unit-conversion / multiply-subtract rules
    without parsing complex phrasing distinctions (e.g., per-unit vs overall, order of ops).
    """
    q = question.lower()
    nums = [int(x) for x in re.findall(r"\b\d+\b", q)]
    if len(nums) < 2:
        return nums[0] if nums else 0

    # Simple unit conversion heuristic (always uses floor division)
    if "meter" in q and "cm" in q:
        return (nums[0] * 100) // max(nums[1], 1)
    if "liter" in q and "ml" in q:
        return (nums[0] * 1000) // max(nums[1], 1)
    if "kg" in q and " g " in f" {q} ":
        return (nums[0] * 1000) // max(nums[1], 1)
    if "hour" in q and "minute" in q:
        return (nums[0] * 60) // max(nums[1], 1)

    # Simple capacity/reserve heuristic (always subtracts reserve once: a*b - c)
    if len(nums) >= 3 and any(w in q for w in ("each", "rack", "shelf", "shelves", "deck", "van")):
        return nums[0] * nums[1] - nums[2]

    # Simple running-total heuristic (always applies add/sub before multiply)
    if "double" in q:
        return (nums[0] - nums[1]) * 2
    if "triple" in q:
        return (nums[0] + nums[1]) * 3
    if "half" in q:
        return (nums[0] + nums[1]) // 2
    return nums[0]


def verify_all_exact() -> dict:
    """Independently check all 12 pairs, 4 donors, 3 smoke cases, zero overlap, and cheap baselines."""
    donors = build_donors()
    pairs = build_eval_pairs()
    smoke = build_smoke_questions()
    assert len(pairs) == 12, f"Expected 12 pairs, got {len(pairs)}"

    # Check every pair has distinct integers and identical numeric multiset
    for p in pairs:
        a0, a1 = p["w0"]["answer"], p["w1"]["answer"]
        assert isinstance(a0, int) and isinstance(a1, int), f"Non-int in {p['pair_id']}"
        assert a0 != a1, f"Pair {p['pair_id']} has identical answers {a0}"
        n0 = sorted(int(x) for x in re.findall(r"\b\d+\b", p["w0"]["question"]))
        n1 = sorted(int(x) for x in re.findall(r"\b\d+\b", p["w1"]["question"]))
        # Note: P01_w0 mentions '4 meters' twice; check set of distinct numbers matches
        assert set(n0) == set(n1), f"Pair {p['pair_id']} number sets differ: {n0} vs {n1}"

    # Verify at least one composition is absent from donor bank
    donor_fams = {d["family"] for d in donors}
    eval_fams = {p["family"] for p in pairs}
    heldout_fams = sorted(eval_fams - donor_fams)
    assert "heldout_comp_total_pack" in heldout_fams

    # Verify zero normalized prompt overlap across donors, smoke, and eval
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()

    donor_norms = {norm(d["question"]) for d in donors}
    smoke_norms = {norm(s["question"]) for s in smoke}
    eval_norms = [norm(p[w]["question"]) for p in pairs for w in ("w0", "w1")]
    assert len(set(eval_norms)) == 24, "Duplicate normalized eval prompts!"
    assert donor_norms.isdisjoint(eval_norms), "Donor/eval prompt overlap!"
    assert smoke_norms.isdisjoint(eval_norms), "Smoke/eval prompt overlap!"
    assert donor_norms.isdisjoint(smoke_norms), "Donor/smoke prompt overlap!"

    # Verify cheap baselines do NOT solve all 12 pairs
    questions, keys = flatten_eval_questions(pairs)
    rule_row_ok = sum(1 for q in questions if cheap_text_number_rule(q["question"]) == keys[q["case_id"]]["answer"])
    rule_pair_ok = sum(
        1 for p in pairs
        if cheap_text_number_rule(p["w0"]["question"]) == p["w0"]["answer"]
        and cheap_text_number_rule(p["w1"]["question"]) == p["w1"]["answer"]
    )
    assert rule_pair_ok < 12, f"Cheap rule solved all 12 pairs ({rule_pair_ok}/12) — ceiling!"

    # Majority baseline (constant prediction = most common integer in eval keys, upper bound)
    maj_val = Counter(k["answer"] for k in keys.values()).most_common(1)[0][0]
    maj_row_ok = sum(1 for k in keys.values() if k["answer"] == maj_val)
    maj_pair_ok = 0  # Impossible to get both worlds right with a constant since a0 != a1!

    return {
        "n_pairs": len(pairs),
        "n_questions": len(questions),
        "n_donors": len(donors),
        "heldout_families": heldout_fams,
        "cheap_rule_rows": f"{rule_row_ok}/24",
        "cheap_rule_pairs": f"{rule_pair_ok}/12",
        "majority_rows": f"{maj_row_ok}/24",
        "majority_pairs": f"{maj_pair_ok}/12",
    }


def export_frozen_files(out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    donors = build_donors()
    pairs = build_eval_pairs()
    smoke = build_smoke_questions()
    questions, keys = flatten_eval_questions(pairs)

    files = {
        "questions.json": questions,
        "keys.json": keys,
        "donors.json": donors,
        "smoke.json": smoke,
    }
    hashes = {}
    for name, obj in files.items():
        p = out_dir / name
        txt = json.dumps(obj, indent=2, sort_keys=True) + "\n"
        p.write_text(txt)
        hashes[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    return hashes


if __name__ == "__main__":
    info = verify_all_exact()
    print("DATASET_VERIFIED:", json.dumps(info, indent=2))
