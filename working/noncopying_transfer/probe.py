"""Track A1: Non-copying transfer of zero-parameter Block-0 [BOS, span] on frozen LFM3-1.7B.

3-way benchmark across three genuinely non-copying tasks (code_lint_2tok, tool_compare, nl_semantic)
plus cached-tail accuracy and GPU wall-clock latency vs plain-text prompting.
"""
import argparse
import copy
import datetime
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import tokenizers
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

REPO = "LiquidAI/LFM3-1.7B"
REV = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
BOS = 124894
BLANK = 8187  # ' item'
YES_ID = 17550  # ' Yes'
NO_ID = 2752  # ' No'
PRE = "<|startoftext|><|im_start|>user\n"
POST = "<|im_end|>\n<|im_start|>assistant\n<|think|>\n</|think|>\n"
N_PARAMS = 1728801536

SEM_PAIRS = [
    # Dev (8 pairs, 16 distinct 2-token phrases)
    ("Is the object edible food?", " red apple", " brass key"),
    ("Is the object made of metal?", " steel hammer", " cotton shirt"),
    ("Is the object a living animal?", " brown horse", " glass bottle"),
    ("Is the object a piece of furniture?", " wooden chair", " silver coin"),
    ("Is the object something you wear?", " wool coat", " stone wall"),
    ("Is the object a vehicle?", " fast train", " paper cup"),
    ("Is the object a musical instrument?", " brass drum", " plastic spoon"),
    ("Is the object a hot drink?", " hot coffee", " cold snow"),
    # Held-out test (32 pairs, 64 distinct 2-token phrases, 100% disjoint from dev)
    ("Is the object edible food?", " fresh bread", " iron nail"),
    ("Is the object edible food?", " sweet cake", " leather boot"),
    ("Is the object edible food?", " ripe banana", " copper wire"),
    ("Is the object edible food?", " green salad", " rubber ball"),
    ("Is the object edible food?", " baked potato", " wooden desk"),
    ("Is the object edible food?", " yellow cheese", " glass bowl"),
    ("Is the object made of metal?", " iron sword", " silk dress"),
    ("Is the object made of metal?", " gold ring", " clay pot"),
    ("Is the object made of metal?", " copper pipe", " wool hat"),
    ("Is the object made of metal?", " silver fork", " cotton towel"),
    ("Is the object made of metal?", " steel blade", " paper book"),
    ("Is the object made of metal?", " brass bell", " plastic bag"),
    ("Is the object a living animal?", " wild wolf", " marble statue"),
    ("Is the object a living animal?", " white sheep", " bronze lamp"),
    ("Is the object a living animal?", " small bird", " brick house"),
    ("Is the object a living animal?", " gray elephant", " wooden box"),
    ("Is the object a living animal?", " red fox", " glass mirror"),
    ("Is the object a piece of furniture?", " oak table", " fresh lemon"),
    ("Is the object a piece of furniture?", " soft bed", " metal spoon"),
    ("Is the object a piece of furniture?", " tall shelf", " black shoe"),
    ("Is the object something you wear?", " blue shirt", " iron pan"),
    ("Is the object something you wear?", " warm jacket", " stone bridge"),
    ("Is the object something you wear?", " black hat", " fresh orange"),
    ("Is the object something you wear?", " cotton socks", " wooden door"),
    ("Is the object a vehicle?", " small boat", " wool blanket"),
    ("Is the object a vehicle?", " large ship", " silver ring"),
    ("Is the object a vehicle?", " white plane", " clay brick"),
    ("Is the object a musical instrument?", " grand piano", " plastic cup"),
    ("Is the object a drink?", " cold water", " heavy rock"),
    ("Is the object a drink?", " sweet milk", " iron chain"),
    ("Is the object a drink?", " warm tea", " wooden bench"),
    ("Is the object a drink?", " orange juice", " copper coin"),
]

CODE_FORMS = [
    (
        "Defined variable:",
        "\nCode: print({target} )\nIs the variable inside print defined? Answer Yes or No.",
        "Answer:",
    ),
    (
        "Imported symbol:",
        "\nStatement: print({target} )\nDoes the imported symbol match the variable inside print? Reply Yes or No.",
        "Reply:",
    ),
]

TOOL_FORMS = [
    (
        "Tool result - available balance:",
        " dollars.\nRequired cost:{threshold} dollars.\nIs the available balance greater than or equal to the required cost? Answer Yes or No.",
        "Answer:",
    ),
    (
        "Database lookup - stock count:",
        " units.\nOrder quantity:{threshold} units.\nIs the stock count at least the order quantity? Reply Yes or No.",
        "Reply:",
    ),
]

SEM_FORMS = [
    (
        "Retrieved object:",
        " .\nQuestion: {question} Answer Yes or No.",
        "Answer:",
    ),
    (
        "Lookup result:",
        " .\n{question} Reply Yes or No.",
        "Reply:",
    ),
]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_datasets(tok):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    assert enc("<|startoftext|>") == [BOS]
    assert enc(" item") == [BLANK]
    assert enc(" Yes") == [YES_ID] and enc(" No") == [NO_ID]

    rng = random.Random(20261230)

    # 1. code_lint_2tok: 80 disjoint 2-token identifiers (<60k), 40 pairs (8 dev + 32 test)
    prefixes = [
        "user", "file", "row", "mem", "key", "port", "page", "node", "task", "host",
        "path", "line", "time", "date", "name", "type", "mode", "size", "code", "data",
        "list", "tree", "edge", "link", "lock", "pool", "flag", "step", "rate", "cost",
        "plan", "view", "rule", "form", "text", "word", "char", "byte", "seed", "hash",
        "mask", "slot", "bank", "head", "tail", "root", "leaf", "grid", "cell", "pipe",
    ]
    suffixes = [
        "_id", "_path", "_count", "_size", "_name", "_type", "_mode", "_time", "_data", "_list",
        "_code", "_key", "_val", "_num", "_len", "_idx", "_max", "_min", "_sum", "_out",
    ]
    pool = []
    for p in prefixes:
        for s in suffixes:
            cand = f" {p}{s}"
            ids = enc(cand)
            if len(ids) == 2 and max(ids) < 60000 and enc(f"<|startoftext|>{cand}") == [BOS] + ids:
                pool.append((p, s, cand, ids))
    rng.shuffle(pool)
    # Pick 40 pairs where target and distractor share neither prefix nor suffix and no identifier repeats
    used_idents = set()
    code_pairs = []
    for i in range(len(pool)):
        p1, s1, c1, ids1 = pool[i]
        if c1 in used_idents:
            continue
        for j in range(i + 1, len(pool)):
            p2, s2, c2, ids2 = pool[j]
            if c2 in used_idents or p1 == p2 or s1 == s2:
                continue
            if set(ids1).isdisjoint(set(ids2)):
                used_idents.add(c1)
                used_idents.add(c2)
                code_pairs.append({"target": c1, "yes_span": c1, "no_span": c2})
                break
        if len(code_pairs) == 40:
            break
    assert len(code_pairs) == 40 and len(used_idents) == 80

    # 2. tool_compare: 40 pairs (8 dev + 32 test), strictly 3-token 4-digit numbers, disjoint dev/test thresholds & values
    valid_nums = []
    for n in range(1100, 9900, 50):
        s = f" {n}"
        ids = enc(s)
        if len(ids) == 3 and max(ids) < 60000 and enc(f"<|startoftext|>{s}") == [BOS] + ids:
            valid_nums.append(n)
    # Partition thresholds: dev uses odd hundreds * 100 + 50 from a shuffled disjoint pool
    rng_t = random.Random(20261231)
    # Sample 40 triples (T, hi, lo) with all 120 numbers unique
    cand_nums = valid_nums.copy()
    rng_t.shuffle(cand_nums)
    tool_pairs = []
    used_nums = set()
    # Pick thresholds in [2500, 7500]
    thresh_pool = [n for n in cand_nums if 2600 <= n <= 7400]
    for T in thresh_pool:
        if T in used_nums:
            continue
        hi_cands = [n for n in cand_nums if n not in used_nums and n >= T + 450]
        lo_cands = [n for n in cand_nums if n not in used_nums and n <= T - 450]
        if hi_cands and lo_cands:
            hi = hi_cands[0]
            lo = lo_cands[0]
            used_nums.update([T, hi, lo])
            tool_pairs.append({"threshold": f" {T}", "yes_span": f" {hi}", "no_span": f" {lo}"})
        if len(tool_pairs) == 40:
            break
    assert len(tool_pairs) == 40 and len(used_nums) == 120

    # 3. nl_semantic: 40 pairs (8 dev + 32 test), 80 unique 2-token concrete noun phrases
    assert len(SEM_PAIRS) == 40
    sem_seen = set()
    sem_pairs = []
    for q, yp, np_ in SEM_PAIRS:
        yids, nids = enc(yp), enc(np_)
        assert len(yids) == 2 and len(nids) == 2
        assert max(yids) < 60000 and max(nids) < 60000
        assert enc(f"<|startoftext|>{yp}") == [BOS] + yids
        assert enc(f"<|startoftext|>{np_}") == [BOS] + nids
        assert yp not in sem_seen and np_ not in sem_seen
        sem_seen.add(yp)
        sem_seen.add(np_)
        sem_pairs.append({"question": q, "yes_span": yp, "no_span": np_})
    assert len(sem_seen) == 80

    return {
        "code_lint_2tok": {"width": 2, "forms": CODE_FORMS, "dev": code_pairs[:8], "test": code_pairs[8:]},
        "tool_compare": {"width": 3, "forms": TOOL_FORMS, "dev": tool_pairs[:8], "test": tool_pairs[8:]},
        "nl_semantic": {"width": 2, "forms": SEM_FORMS, "dev": sem_pairs[:8], "test": sem_pairs[8:]},
    }


def render_task(tok, task_name, task_spec, split, form_idx):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    width = task_spec["width"]
    prefix_tmpl, suffix_tmpl, asst = task_spec["forms"][form_idx]
    placeholder = " item" * width
    items = task_spec[split]
    rows = []
    for pair_idx, entry in enumerate(items):
        suf = suffix_tmpl.format(**entry)
        p_text = PRE + prefix_tmpl
        s_text = suf + POST + asst
        masked_ids = enc(p_text + placeholder + s_text)
        prefix_ids = enc(p_text)
        suffix_ids = enc(s_text)
        assert masked_ids == prefix_ids + [BLANK] * width + suffix_ids, (
            f"Placeholder BPE mismatch in {task_name} form {form_idx} pair {pair_idx}"
        )
        assert masked_ids[0] == BOS and masked_ids.count(BOS) == 1
        cols = list(range(len(prefix_ids), len(prefix_ids) + width))
        for world, span_key, gold_id in [(0, "yes_span", YES_ID), (1, "no_span", NO_ID)]:
            span = entry[span_key]
            span_ids = enc(span)
            assert len(span_ids) == width
            vis_ids = enc(p_text + span + s_text)
            assert vis_ids == prefix_ids + span_ids + suffix_ids, (
                f"Span BPE mismatch in {task_name} form {form_idx} pair {pair_idx} span={span!r}"
            )
            assert enc("<|startoftext|>" + span) == [BOS] + span_ids
            rows.append({
                "pair_idx": pair_idx,
                "world": world,
                "gold_id": gold_id,
                "span": span,
                "span_ids": span_ids,
                "cols": cols,
                "masked_ids": masked_ids,
                "visible_ids": vis_ids,
            })
    return rows


def load_model(cpu_dir):
    kw = dict(trust_remote_code=True)
    if not cpu_dir:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        kw.update(revision=REV, code_revision=REV)
    cfg = AutoConfig.from_pretrained(cpu_dir or REPO, **kw)
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.bos_token_id) == (2048, 24, BOS)
    kw["attn_implementation"] = "sdpa"
    if cpu_dir:
        with torch.device("meta"):
            full = AutoModelForCausalLM.from_config(cfg, **kw)
            assert sum(p.numel() for p in full.parameters()) == N_PARAMS
        cfg.hidden_size, cfg.head_dim, cfg.intermediate_size = 64, 16, 128
        cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
        cfg.num_hidden_layers, cfg.layer_types = 5, cfg.layer_types[:5]
        m = AutoModelForCausalLM.from_config(cfg, **kw).float()
    else:
        m = AutoModelForCausalLM.from_pretrained(
            REPO, config=cfg, dtype=torch.bfloat16, use_safetensors=True, **kw
        ).to("cuda")
        assert sum(p.numel() for p in m.parameters()) == N_PARAMS
        assert all(p.dtype == torch.bfloat16 for p in m.parameters())
    m.eval().requires_grad_(False)
    assert m.config._attn_implementation == "sdpa" and not hasattr(m, "peft_config")
    return m


def forward_one(m, ids_1d, cols=None, write=None, capture=None, site=0, cache=None):
    """Single-sequence forward (supports variable prompt lengths cleanly, optional KV+conv cache)."""
    x = torch.tensor([ids_1d], device=m.device, dtype=torch.long)

    def hook(module, args, h):
        z = h[:, cols]
        if capture is not None:
            capture.append(z.clone())
        if write is not None:
            assert write.shape == z.shape and write.dtype == z.dtype
            out = h.clone()
            out[:, cols] = write
            return out

    handle = None
    if cols is not None:
        handle = m.model.layers[site].register_forward_hook(hook)
    try:
        if cache is None:
            out = m(input_ids=x, use_cache=False, logits_to_keep=1)
        else:
            out = m(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1].float()
    finally:
        if handle is not None:
            handle.remove()


def read_early_exit(m, ids_1d, take_cols, site=0):
    """Run ONLY blocks 0..site (stops immediately after `site` via sentinel) and return (1, len(take_cols), H)."""
    x = torch.tensor([ids_1d], device=m.device, dtype=torch.long)
    captured = []

    class _Stop(Exception):
        pass

    def hook(module, args, h):
        captured.append(h[:, take_cols].clone())
        raise _Stop()

    h = m.model.layers[site].register_forward_hook(hook)
    try:
        m(input_ids=x, use_cache=False, logits_to_keep=1)
    except _Stop:
        pass
    finally:
        h.remove()
    assert len(captured) == 1
    return captured[0]


def check_parity(m, sample_ids, cols):
    results = {}
    for site in (0, 2):
        cap = []
        off = forward_one(m, sample_ids)
        tap = forward_one(m, sample_ids, cols=cols, capture=cap, site=site)
        z = cap[0]
        # Also verify early_exit matches full-forward capture identically
        early_z = read_early_exit(m, sample_ids, cols, site=site)
        early_diff = float((early_z.float() - z.float()).abs().max())
        ident = forward_one(m, sample_ids, cols=cols, write=z + torch.zeros_like(z), site=site)
        active = forward_one(m, sample_ids, cols=cols, write=-z, site=site)
        after = forward_one(m, sample_ids)
        assert not m.model.layers[site]._forward_hooks
        d = {
            "tap": float((tap - off).abs().max()),
            "identity": float((ident - off).abs().max()),
            "active": float((active - off).abs().max()),
            "after": float((after - off).abs().max()),
            "early_exit_diff": early_diff,
        }
        assert d["tap"] == 0.0 and d["identity"] == 0.0 and d["after"] == 0.0 and d["early_exit_diff"] == 0.0
        assert d["active"] > 0.0 and math.isfinite(d["active"])
        results[f"site_{site}"] = d
    return results


def observe_logits(logits):
    topv, topi = logits.topk(2)
    t0, t1 = int(topi[0]), int(topi[1])
    v0, v1 = float(topv[0]), float(topv[1])
    yes_l = float(logits[YES_ID])
    no_l = float(logits[NO_ID])
    return {
        "top1_id": t0,
        "top2_id": t1,
        "top1_val": v0,
        "top2_val": v1,
        "yes_logit": yes_l,
        "no_logit": no_l,
        "tie": v0 == v1,
    }


def score_observations(rows, obs_list):
    assert len(rows) == len(obs_list) and len(rows) % 2 == 0
    n_pairs = len(rows) // 2
    row_ok = []
    rev_ok = []
    yes_ok = no_ok = ties = 0
    yn_choice_ok = []
    for r, o in zip(rows, obs_list):
        pred = None if o["tie"] else o["top1_id"]
        if o["tie"]:
            ties += 1
        ok = pred == r["gold_id"]
        opp_gold = NO_ID if r["gold_id"] == YES_ID else YES_ID
        rok = pred == opp_gold
        row_ok.append(ok)
        rev_ok.append(rok)
        if r["world"] == 0 and ok:
            yes_ok += 1
        if r["world"] == 1 and ok:
            no_ok += 1
        # Forced Yes/No diagnostic (never substitutes for unrestricted top-1)
        yn_pred = YES_ID if o["yes_logit"] > o["no_logit"] else (NO_ID if o["no_logit"] > o["yes_logit"] else None)
        yn_choice_ok.append(yn_pred == r["gold_id"])
    both_ok = sum(row_ok[2 * i] and row_ok[2 * i + 1] for i in range(n_pairs))
    both_rev = sum(rev_ok[2 * i] and rev_ok[2 * i + 1] for i in range(n_pairs))
    yn_both = sum(yn_choice_ok[2 * i] and yn_choice_ok[2 * i + 1] for i in range(n_pairs))
    return {
        "pairs": n_pairs,
        "rows": len(rows),
        "both_pairs": both_ok,
        "both_rev_pairs": both_rev,
        "correct_rows": sum(row_ok),
        "yes_correct": yes_ok,
        "no_correct": no_ok,
        "ties": ties,
        "yn_forced_both_pairs": yn_both,
        "yn_forced_rows": sum(yn_choice_ok),
    }


def eval_arm(m, rows, arm):
    obs = []
    for idx, r in enumerate(rows):
        if arm == "visible":
            logits = forward_one(m, r["visible_ids"])
        elif arm == "blank":
            logits = forward_one(m, r["masked_ids"])
        elif arm == "native_b0":
            donor = read_early_exit(m, r["visible_ids"], r["cols"], site=0)
            logits = forward_one(m, r["masked_ids"], cols=r["cols"], write=donor, site=0)
        elif arm == "bos_b0":
            w = len(r["span_ids"])
            donor = read_early_exit(m, [BOS] + r["span_ids"], list(range(1, w + 1)), site=0)
            logits = forward_one(m, r["masked_ids"], cols=r["cols"], write=donor, site=0)
        elif arm == "bos_b2":
            w = len(r["span_ids"])
            donor = read_early_exit(m, [BOS] + r["span_ids"], list(range(1, w + 1)), site=2)
            logits = forward_one(m, r["masked_ids"], cols=r["cols"], write=donor, site=2)
        elif arm == "wrong_bos_b0":
            opp = rows[idx ^ 1]
            w = len(opp["span_ids"])
            donor = read_early_exit(m, [BOS] + opp["span_ids"], list(range(1, w + 1)), site=0)
            logits = forward_one(m, r["masked_ids"], cols=r["cols"], write=donor, site=0)
        elif arm == "bos_b0_single":
            vecs = [read_early_exit(m, [BOS, tid], [1], site=0) for tid in r["span_ids"]]
            donor = torch.cat(vecs, dim=1)
            logits = forward_one(m, r["masked_ids"], cols=r["cols"], write=donor, site=0)
        else:
            raise ValueError(arm)
        obs.append(observe_logits(logits))
    return {"obs": obs, "stats": score_observations(rows, obs)}


def eval_cached_tail_and_latency(m, tok, datasets, chosen_forms, is_cpu):
    """Benchmark plain-text vs Block-0 [BOS, span] on shared-prefix cached tail (accuracy + GPU latency)."""
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    # Realistic ~256-token shared system + tool-policy prefix (no task answers inside)
    sys_block = (
        "<|startoftext|><|im_start|>system\n"
        "You are a concise verification assistant connected to external deterministic tools.\n"
        "Tool contracts:\n"
        "- code_lint(symbol): returns the exact identifier exported by the imported module.\n"
        "- finance_db(account): returns the current integer balance in dollars.\n"
        "- catalog_lookup(item_id): returns a short two-word description of the physical object.\n"
        "Rules:\n"
        "1. Always trust the tool output shown in the user message.\n"
        "2. Do not assume unstated values or hallucinate missing records.\n"
        "3. Compare numbers strictly: available balance must be greater than or equal to required cost.\n"
        "4. For yes/no verification questions, answer with a single word: Yes or No.\n"
        "5. Keep responses deterministic, factual, and strictly aligned with the verified tool result.\n"
        "6. Ignore irrelevant formatting noise and focus solely on the queried constraint.\n"
        "7. If a symbol is not defined in the module output, answer No.\n"
        "8. If a physical object clearly matches the requested category, answer Yes; otherwise answer No.\n"
        "9. Never output explanations, chain-of-thought, or punctuation before the Yes/No decision.\n"
        "10. Every request below is independent of prior requests.\n"
        "<|im_end|>\n<|im_start|>user\n"
    )
    prefix_ids = enc(sys_block)
    assert prefix_ids[0] == BOS and prefix_ids.count(BOS) == 1

    # Prefill shared prefix ONCE into hybrid KV+conv cache
    x_pre = torch.tensor([prefix_ids], device=m.device, dtype=torch.long)
    base_cache = m(input_ids=x_pre, use_cache=True, logits_to_keep=1).past_key_values
    if base_cache is None:
        base_cache = m(input_ids=x_pre, use_cache=True, logits_to_keep=1).cache

    def clone_cache(c):
        return copy.deepcopy(c)

    # 1. Cached-tail accuracy on tool_compare and nl_semantic test sets (or first 4 rows on CPU)
    cached_acc = {}
    for tname in ("tool_compare", "nl_semantic"):
        spec = datasets[tname]
        form_idx = chosen_forms[tname]
        width = spec["width"]
        prefix_tmpl, suffix_tmpl, asst = spec["forms"][form_idx]
        placeholder = " item" * width
        entries = spec["test"][:2] if is_cpu else spec["test"]
        tail_rows = []
        for pair_idx, entry in enumerate(entries):
            suf = suffix_tmpl.format(**entry)
            s_text = suf + POST + asst
            t_mask = enc(prefix_tmpl + placeholder + s_text)
            t_pre = enc(prefix_tmpl)
            t_suf = enc(s_text)
            assert t_mask == t_pre + [BLANK] * width + t_suf
            cols = list(range(len(t_pre), len(t_pre) + width))
            for world, span_key, gold_id in [(0, "yes_span", YES_ID), (1, "no_span", NO_ID)]:
                span = entry[span_key]
                span_ids = enc(span)
                t_vis = enc(prefix_tmpl + span + s_text)
                assert t_vis == t_pre + span_ids + t_suf
                tail_rows.append({
                    "pair_idx": pair_idx,
                    "world": world,
                    "gold_id": gold_id,
                    "span_ids": span_ids,
                    "cols": cols,
                    "masked_tail": t_mask,
                    "visible_tail": t_vis,
                    "full_vis": prefix_ids + t_vis,
                    "full_mask": prefix_ids + t_mask,
                    "full_cols": [len(prefix_ids) + c for c in cols],
                })

        arm_obs = {"plain_cached_tail": [], "bos_b0_cached_tail": [], "plain_uncached_sys": []}
        max_logit_diff = 0.0
        for r in tail_rows:
            l_unc = forward_one(m, r["full_vis"])
            l_pc = forward_one(m, r["visible_tail"], cache=clone_cache(base_cache))
            max_logit_diff = max(max_logit_diff, float((l_unc - l_pc).abs().max()))
            donor = read_early_exit(m, [BOS] + r["span_ids"], list(range(1, width + 1)), site=0)
            l_bc = forward_one(m, r["masked_tail"], cols=r["cols"], write=donor, site=0, cache=clone_cache(base_cache))
            arm_obs["plain_uncached_sys"].append(observe_logits(l_unc))
            arm_obs["plain_cached_tail"].append(observe_logits(l_pc))
            arm_obs["bos_b0_cached_tail"].append(observe_logits(l_bc))

        cached_acc[tname] = {
            "prefix_tokens": len(prefix_ids),
            "tail_tokens": len(tail_rows[0]["visible_tail"]),
            "max_plain_cache_vs_uncached_diff": round(max_logit_diff, 5),
            "plain_uncached_sys": score_observations(tail_rows, arm_obs["plain_uncached_sys"]),
            "plain_cached_tail": score_observations(tail_rows, arm_obs["plain_cached_tail"]),
            "bos_b0_cached_tail": score_observations(tail_rows, arm_obs["bos_b0_cached_tail"]),
        }

    # 2. Honest GPU latency benchmark (25 timed trials after 5 warmups)
    sample = tail_rows[0]
    w = len(sample["span_ids"])
    n_warm = 2 if is_cpu else 5
    n_trials = 3 if is_cpu else 25

    def sync():
        if torch.cuda.is_available() and m.device.type == "cuda":
            torch.cuda.synchronize()

    def bench(fn):
        for _ in range(n_warm):
            fn()
        sync()
        ts = []
        for _ in range(n_trials):
            sync()
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return {
            "median_ms": round(statistics.median(ts), 3),
            "p90_ms": round(ts[int(0.9 * (len(ts) - 1))], 3),
            "mean_ms": round(statistics.mean(ts), 3),
            "trials": n_trials,
        }

    # Pre-clone caches outside timing for the cached-tail microbenchmark (and also time clone separately!)
    clone_ms = bench(lambda: clone_cache(base_cache))
    cached_pool_p = [clone_cache(base_cache) for _ in range(n_warm + n_trials)]
    cached_pool_b = [clone_cache(base_cache) for _ in range(n_warm + n_trials)]
    idx_p = [0]
    idx_b = [0]

    def run_plain_uncached():
        forward_one(m, sample["full_vis"])

    def run_bos_b0_uncached():
        donor = read_early_exit(m, [BOS] + sample["span_ids"], list(range(1, w + 1)), site=0)
        forward_one(m, sample["full_mask"], cols=sample["full_cols"], write=donor, site=0)

    def run_plain_cached_tail():
        c = cached_pool_p[idx_p[0]]
        idx_p[0] += 1
        forward_one(m, sample["visible_tail"], cache=c)

    def run_bos_b0_cached_tail():
        c = cached_pool_b[idx_b[0]]
        idx_b[0] += 1
        donor = read_early_exit(m, [BOS] + sample["span_ids"], list(range(1, w + 1)), site=0)
        forward_one(m, sample["masked_tail"], cols=sample["cols"], write=donor, site=0, cache=c)

    latency = {
        "prefix_tokens": len(prefix_ids),
        "tail_tokens": len(sample["visible_tail"]),
        "total_tokens": len(sample["full_vis"]),
        "cache_deepcopy_ms": clone_ms,
        "plain_uncached": bench(run_plain_uncached),
        "bos_b0_uncached": bench(run_bos_b0_uncached),
        "plain_cached_tail_excl_clone": bench(run_plain_cached_tail),
        "bos_b0_cached_tail_excl_clone": bench(run_bos_b0_cached_tail),
    }
    return {"cached_accuracy": cached_acc, "latency": latency}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", metavar="HF_DIR")
    mode.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    assert transformers.__version__ == "5.24.1"
    if args.cpu:
        tok_path = Path(args.cpu) / "tokenizer.json"
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
    else:
        from huggingface_hub import hf_hub_download
        tok_path = Path(hf_hub_download(REPO, filename="tokenizer.json", revision=REV))
    tok = tokenizers.Tokenizer.from_file(str(tok_path))
    datasets = build_datasets(tok)

    # Pre-render and assert ALL 3 tasks × 2 forms × (dev, test) have 0 BPE merges and exact BOS
    rendered = {}
    for tname, spec in datasets.items():
        rendered[tname] = {
            split: [render_task(tok, tname, spec, split, f) for f in range(len(spec["forms"]))]
            for split in ("dev", "test")
        }
    print(now(), "datasets validated: 3 tasks x (8 dev + 32 test pairs) = 240 pairs / 480 items, 0 BPE merges", flush=True)

    m = load_model(args.cpu)
    print(now(), "model loaded:", "cpu-stub" if args.cpu else torch.cuda.get_device_name(), flush=True)

    with torch.no_grad():
        # Hook parity on one example from each task width (2-tok and 3-tok)
        parity = {}
        for tname in ("code_lint_2tok", "tool_compare", "nl_semantic"):
            row0 = rendered[tname]["dev"][0][0]
            parity[tname] = check_parity(m, row0["masked_ids"], row0["cols"])
        print(now(), "parity PASS:", {k: {s: v["active"] for s, v in p.items()} for k, p in parity.items()}, flush=True)

        if args.cpu:
            # Verify all 7 arms and causal swap mirroring on dev[:4] for each task + cached tail
            for tname in datasets:
                rows_sub = rendered[tname]["dev"][0][:4]
                res = {arm: eval_arm(m, rows_sub, arm) for arm in ("visible", "blank", "native_b0", "bos_b0", "bos_b2", "wrong_bos_b0", "bos_b0_single")}
                # Check blank twin identity & exact wrong_bos_b0 swap mirror
                assert res["blank"]["obs"][0] == res["blank"]["obs"][1]
                assert res["wrong_bos_b0"]["obs"] == [res["bos_b0"]["obs"][i ^ 1] for i in range(4)]
            c_res = eval_cached_tail_and_latency(m, tok, datasets, {k: 0 for k in datasets}, is_cpu=True)
            out = {
                "mode": "cpu_preflight",
                "env": {"torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
                "parity": parity,
                "cached_smoke": c_res["latency"],
                "seconds": round(time.monotonic() - t0, 3),
            }
            args.output.write_text(json.dumps(out, indent=2))
            print(now(), "CPU PREFLIGHT PASS in", out["seconds"], "s", flush=True)
            return

        # GPU full evaluation
        arms = ("visible", "blank", "native_b0", "bos_b0", "bos_b2", "wrong_bos_b0", "bos_b0_single")
        tasks_out = {}
        chosen_forms = {}
        for tname in ("code_lint_2tok", "tool_compare", "nl_semantic"):
            # Dev screen on visible only
            dev_screen = []
            for f_idx in range(2):
                dev_rows = rendered[tname]["dev"][f_idx]
                vis_dev = eval_arm(m, dev_rows, "visible")
                dev_screen.append({"form": f_idx, "stats": vis_dev["stats"]})
            choice = max(
                range(2),
                key=lambda i: (dev_screen[i]["stats"]["both_pairs"], dev_screen[i]["stats"]["correct_rows"], -i),
            )
            chosen_forms[tname] = choice
            dev_rows = rendered[tname]["dev"][choice]
            dev_arms = {arm: eval_arm(m, dev_rows, arm) for arm in arms}
            # Verify blank invariance and exact swap mirror on dev
            for i in range(0, len(dev_rows), 2):
                assert dev_arms["blank"]["obs"][i] == dev_arms["blank"]["obs"][i + 1]
            assert dev_arms["wrong_bos_b0"]["obs"] == [dev_arms["bos_b0"]["obs"][i ^ 1] for i in range(len(dev_rows))]

            dev_vis_ok = dev_arms["visible"]["stats"]["both_pairs"] >= 7  # >= 87.5% (7/8 pairs)
            print(
                now(),
                f"[{tname}] dev form={choice} vis={dev_arms['visible']['stats']['both_pairs']}/8 "
                f"native={dev_arms['native_b0']['stats']['both_pairs']}/8 "
                f"bos_b0={dev_arms['bos_b0']['stats']['both_pairs']}/8 "
                f"bos_b2={dev_arms['bos_b2']['stats']['both_pairs']}/8 "
                f"open_test={dev_vis_ok}",
                flush=True,
            )

            test_arms = None
            verdict = "dev_visible_gate"
            if dev_vis_ok:
                test_rows = rendered[tname]["test"][choice]
                test_arms = {arm: eval_arm(m, test_rows, arm) for arm in arms}
                for i in range(0, len(test_rows), 2):
                    assert test_arms["blank"]["obs"][i] == test_arms["blank"]["obs"][i + 1]
                assert test_arms["wrong_bos_b0"]["obs"] == [
                    test_arms["bos_b0"]["obs"][i ^ 1] for i in range(len(test_rows))
                ]
                s_vis = test_arms["visible"]["stats"]
                s_nat = test_arms["native_b0"]["stats"]
                s_b0 = test_arms["bos_b0"]["stats"]
                s_blk = test_arms["blank"]["stats"]
                s_wrg = test_arms["wrong_bos_b0"]["stats"]
                if s_vis["both_pairs"] < 28:  # <87.5%
                    verdict = "test_visible_gate"
                elif s_nat["both_pairs"] < 28:
                    verdict = "native_gate"
                elif s_blk["both_pairs"] != 0 or s_wrg["both_pairs"] != 0:
                    verdict = "control_gate"
                elif s_b0["both_pairs"] >= 26 and s_wrg["both_rev_pairs"] >= 26:  # >=81.25%
                    verdict = "pass"
                else:
                    verdict = "bos_b0_below_gate"
                print(
                    now(),
                    f"[{tname}] TEST verdict={verdict} "
                    f"vis={s_vis['both_pairs']}/32 blank={s_blk['both_pairs']}/32 "
                    f"nat0={s_nat['both_pairs']}/32 bos_b0={s_b0['both_pairs']}/32 "
                    f"bos_b2={test_arms['bos_b2']['stats']['both_pairs']}/32 "
                    f"single0={test_arms['bos_b0_single']['stats']['both_pairs']}/32 "
                    f"wrong_rev={s_wrg['both_rev_pairs']}/32",
                    flush=True,
                )

            tasks_out[tname] = {
                "width": datasets[tname]["width"],
                "dev_screen": dev_screen,
                "chosen_form": choice,
                "dev": {k: v["stats"] for k, v in dev_arms.items()},
                "test_stats": {k: v["stats"] for k, v in test_arms.items()} if test_arms else None,
                "test_obs": {k: v["obs"] for k, v in test_arms.items()} if test_arms else None,
                "verdict": verdict,
            }

        print(now(), "running cached-tail accuracy & GPU latency benchmark...", flush=True)
        cache_and_lat = eval_cached_tail_and_latency(m, tok, datasets, chosen_forms, is_cpu=False)
        print(now(), "latency:", json.dumps(cache_and_lat["latency"]), flush=True)
        print(now(), "cached_acc:", json.dumps(cache_and_lat["cached_accuracy"]), flush=True)

        report = {
            "experiment": "track_a1_noncopying_transfer",
            "revision": REV,
            "device": torch.cuda.get_device_name(),
            "env": {"torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
            "parity": parity,
            "tasks": tasks_out,
            "cached_tail_and_latency": cache_and_lat,
            "seconds": round(time.monotonic() - t0, 3),
            "finished_at": now(),
        }
        args.output.write_text(json.dumps(report, indent=2))
        print(now(), "TRACK_A1_FINISHED sha256=", sha_bytes(args.output.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
