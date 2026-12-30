"""Track A2: Can a single continuous soft latent slot beat 1-token hard text argmax on ambiguous 2-step reasoning?

Part 1 (oracle_superpos_lookup): Exact 50/50 superposition of two hypotheses {k0, k1} in 1 slot at Block 0 vs Block 2
  (both linear hidden mix and expected-embedding forward) vs 1-token hard commit (0/32 pairs ceiling) and 2-token plain text.
Part 2 (end2end_ambig_relay): Real ambiguous Step-1 LFM3-1.7B forward -> full-vocab softmax(z1/T) @ E -> Step-2 disambiguation.
Part 3 (alpha_sweep): Diagnostic weight sweep (0.5/0.5 to 0.9/0.1) to measure minority-branch survival.
"""
import argparse
import datetime
import hashlib
import json
import math
import random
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
PRE = "<|startoftext|><|im_start|>user\n"
POST = "<|im_end|>\n<|im_start|>assistant\n<|think|>\n</|think|>\n"
N_PARAMS = 1728801536

KEYS = list("ABCDEFGHJK")  # 10 single-token keys
VALS = list("MNPQRSTUVW")  # 10 single-token values


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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
    m.eval().requires_grad_(False)
    assert m.config._attn_implementation == "sdpa" and not hasattr(m, "peft_config")
    return m


def forward_one(m, ids_1d, cols=None, write=None, capture=None, site=0):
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
        return m(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        if handle is not None:
            handle.remove()


def read_early_ids(m, ids_1d, take_cols, site=0):
    x = torch.tensor([ids_1d], device=m.device, dtype=torch.long)
    cap = []

    class _Stop(Exception):
        pass

    def hook(module, args, h):
        cap.append(h[:, take_cols].clone())
        raise _Stop()

    h = m.model.layers[site].register_forward_hook(hook)
    try:
        m(input_ids=x, use_cache=False, logits_to_keep=1)
    except _Stop:
        pass
    finally:
        h.remove()
    assert len(cap) == 1
    return cap[0]


def read_early_embeds(m, embeds_3d, take_cols, site=0):
    """Run blocks 0..site on inputs_embeds (1, L, H) and return (1, len(take_cols), H)."""
    cap = []

    class _Stop(Exception):
        pass

    def hook(module, args, h):
        cap.append(h[:, take_cols].clone())
        raise _Stop()

    h = m.model.layers[site].register_forward_hook(hook)
    try:
        m(inputs_embeds=embeds_3d, use_cache=False, logits_to_keep=1)
    except _Stop:
        pass
    finally:
        h.remove()
    assert len(cap) == 1
    return cap[0]


def check_parity(m, tok, sample_ids, col_idx):
    emb = m.get_input_embeddings().weight
    bos_e = emb[BOS:BOS + 1]
    k_id = tok.encode(" A", add_special_tokens=False).ids[0]
    k_e = emb[k_id:k_id + 1]
    two_e = torch.cat([bos_e, k_e], dim=0).unsqueeze(0)
    out = {}
    for site in (0, 2):
        h_ids = read_early_ids(m, [BOS, k_id], [1], site=site)
        h_emb = read_early_embeds(m, two_e, [1], site=site)
        emb_diff = float((h_ids.float() - h_emb.float()).abs().max())
        off = forward_one(m, sample_ids)
        cap = []
        tap = forward_one(m, sample_ids, cols=[col_idx], capture=cap, site=site)
        ident = forward_one(m, sample_ids, cols=[col_idx], write=cap[0] + torch.zeros_like(cap[0]), site=site)
        active = forward_one(m, sample_ids, cols=[col_idx], write=-cap[0], site=site)
        after = forward_one(m, sample_ids)
        assert not m.model.layers[site]._forward_hooks
        d = {
            "emb_vs_ids_diff": emb_diff,
            "tap": float((tap - off).abs().max()),
            "identity": float((ident - off).abs().max()),
            "active": float((active - off).abs().max()),
            "after": float((after - off).abs().max()),
        }
        assert d["emb_vs_ids_diff"] == 0.0 and d["tap"] == 0.0 and d["identity"] == 0.0 and d["after"] == 0.0
        assert d["active"] > 0.0 and math.isfinite(d["active"])
        out[f"site_{site}"] = d
    return out


def build_panel(tok):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    k_ids = {k: enc(" " + k)[0] for k in KEYS}
    v_ids = {v: enc(" " + v)[0] for v in VALS}
    assert all(len(enc(" " + k)) == 1 for k in KEYS)
    assert all(len(enc(" " + v)) == 1 for v in VALS)
    assert len(set(k_ids.values()) | set(v_ids.values())) == 20
    for ch, tid in {**k_ids, **v_ids}.items():
        assert enc("<|startoftext|> " + ch) == [BOS, tid]

    # Build 40 distinct counterfactual pairs (8 dev + 32 test), disjoint unordered key pairs between dev & test!
    all_pairs = [(KEYS[i], KEYS[j]) for i in range(len(KEYS)) for j in range(i + 1, len(KEYS))]
    assert len(all_pairs) == 45
    rng = random.Random(20261232)
    rng.shuffle(all_pairs)
    chosen_pairs = all_pairs[:40]

    panel = []
    for idx, (k0, k1) in enumerate(chosen_pairs):
        rem_keys = [k for k in KEYS if k not in (k0, k1)]
        d_keys = rng.sample(rem_keys, 3)
        vs = rng.sample(VALS, 5)
        v0, v1, w1, w2, w3 = vs
        # Shuffle table row order independently for world 0 and world 1 (so matching key isn't always at row 0!)
        t0 = [(k0, v0), (d_keys[0], w1), (d_keys[1], w2), (d_keys[2], w3)]
        t1 = [(k1, v1), (d_keys[0], w1), (d_keys[1], w2), (d_keys[2], w3)]
        rng.shuffle(t0)
        rng.shuffle(t1)
        # Step 1 ambiguous prompt order balanced (even idx: k0 then k1; odd idx: k1 then k0)
        s1_order = [k0, k1] if idx % 2 == 0 else [k1, k0]
        panel.append({
            "pair_idx": idx,
            "k0": k0, "k1": k1,
            "v0": v0, "v1": v1,
            "d_keys": d_keys,
            "table0": t0,
            "table1": t1,
            "s1_order": s1_order,
        })
    return k_ids, v_ids, panel[:8], panel[8:]


def render_step2(tok, k_ids, v_ids, entries, form_idx):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    headers = [
        "Copy the matching line.\n",
        "Match the key in the list and output its value.\n",
    ]
    hdr = headers[form_idx]
    rows = []
    for e in entries:
        for world, (table, gold_k, gold_v, other_k) in enumerate([
            (e["table0"], e["k0"], e["v0"], e["k1"]),
            (e["table1"], e["k1"], e["v1"], e["k0"]),
        ]):
            lines = "\n".join(f"- {k}: {v}" for k, v in table)
            masked_text = PRE + hdr + lines + POST + "- item:"
            vis_text = PRE + hdr + lines + POST + f"- {gold_k}:"
            # Honest 2-token plain text comparator: list both candidate keys
            both_text = (
                PRE
                + "One of the two candidate keys appears in the list. Output its value.\n"
                + lines
                + f"\nCandidates: {e['k0']} or {e['k1']}."
                + POST
                + "Value:"
            )
            m_ids = enc(masked_text)
            v_ids_seq = enc(vis_text)
            b_ids_seq = enc(both_text)
            assert m_ids[0] == BOS and m_ids.count(BOS) == 1 and m_ids[-2] == BLANK
            assert v_ids_seq == m_ids[:-2] + [k_ids[gold_k], m_ids[-1]]
            rows.append({
                "pair_idx": e["pair_idx"],
                "world": world,
                "k0": e["k0"], "k1": e["k1"],
                "k0_id": k_ids[e["k0"]], "k1_id": k_ids[e["k1"]],
                "d0_id": k_ids[e["d_keys"][0]], "d1_id": k_ids[e["d_keys"][1]],
                "gold_k": gold_k, "gold_k_id": k_ids[gold_k],
                "other_k_id": k_ids[other_k],
                "gold_v": gold_v, "gold_v_id": v_ids[gold_v],
                "table_v_ids": [v_ids[v] for _, v in table],
                "masked_ids": m_ids,
                "visible_ids": v_ids_seq,
                "plain_2tok_ids": b_ids_seq,
                "q_col": len(m_ids) - 2,
                "s1_order": e["s1_order"],
            })
    return rows


def observe(logits, r):
    topv, topi = logits.topk(2)
    t0, t1 = int(topi[0]), int(topi[1])
    v0, v1 = float(topv[0]), float(topv[1])
    return {
        "top1_id": t0,
        "top2_id": t1,
        "top1_val": v0,
        "top2_val": v1,
        "tie": v0 == v1,
        "gold_val": float(logits[r["gold_v_id"]]),
        "in_table": t0 in r["table_v_ids"],
    }


def score(rows, obs):
    assert len(rows) == len(obs) and len(rows) % 2 == 0
    n_pairs = len(rows) // 2
    ok = [(not o["tie"]) and (o["top1_id"] == r["gold_v_id"]) for r, o in zip(rows, obs)]
    both = sum(ok[2 * i] and ok[2 * i + 1] for i in range(n_pairs))
    w0 = sum(ok[2 * i] for i in range(n_pairs))
    w1 = sum(ok[2 * i + 1] for i in range(n_pairs))
    ties = sum(o["tie"] for o in obs)
    in_tab_miss = sum((not b) and (not o["tie"]) and o["in_table"] for b, o in zip(ok, obs))
    out_tab_miss = sum((not b) and (not o["tie"]) and (not o["in_table"]) for b, o in zip(ok, obs))
    return {
        "pairs": n_pairs,
        "rows": len(rows),
        "both_pairs": both,
        "correct_rows": sum(ok),
        "world0_correct": w0,
        "world1_correct": w1,
        "ties": ties,
        "in_table_misses": in_tab_miss,
        "outside_misses": out_tab_miss,
    }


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
    k_ids, v_ids, dev_entries, test_entries = build_panel(tok)
    dev_forms = [render_step2(tok, k_ids, v_ids, dev_entries, f) for f in range(2)]
    test_forms = [render_step2(tok, k_ids, v_ids, test_entries, f) for f in range(2)]
    print(now(), "A2 panel validated: 8 dev + 32 test counterfactual pairs, disjoint key pairs", flush=True)

    m = load_model(args.cpu)
    emb = m.get_input_embeddings().weight  # (V, H) in model dtype
    bos_emb = emb[BOS:BOS + 1]  # (1, H)

    with torch.no_grad():
        parity = check_parity(m, tok, dev_forms[0][0]["masked_ids"], dev_forms[0][0]["q_col"])
        print(now(), "parity PASS:", parity, flush=True)

        # Precompute per-key [BOS, k] states at site 0 and site 2
        key_h = {
            site: {tid: read_early_ids(m, [BOS, tid], [1], site=site) for tid in k_ids.values()}
            for site in (0, 2)
        }

        def eval_oracle_superpos(rows):
            arms_obs = {
                k: [] for k in (
                    "visible_single_oracle", "hard_1tok_commit_k0", "plain_text_2tok_or", "blank",
                    "soft_b0_mix", "soft_b0_emb", "soft_b2_mix", "soft_b2_emb", "wrong_b0_mix",
                )
            }
            for r in rows:
                q_col = r["q_col"]
                arms_obs["visible_single_oracle"].append(observe(forward_one(m, r["visible_ids"]), r))
                # 1-token hard commit to k0 across both worlds (exact iso-slot baseline)
                hard_ids = r["masked_ids"][:-2] + [r["k0_id"], r["masked_ids"][-1]]
                arms_obs["hard_1tok_commit_k0"].append(observe(forward_one(m, hard_ids), r))
                arms_obs["plain_text_2tok_or"].append(observe(forward_one(m, r["plain_2tok_ids"]), r))
                arms_obs["blank"].append(observe(forward_one(m, r["masked_ids"]), r))

                # 50/50 superposition at Block 0 and Block 2
                mix_e = (0.5 * emb[r["k0_id"]].float() + 0.5 * emb[r["k1_id"]].float()).to(m.dtype).unsqueeze(0)
                two_e = torch.cat([bos_emb, mix_e], dim=0).unsqueeze(0)

                h0_mix = (0.5 * key_h[0][r["k0_id"]].float() + 0.5 * key_h[0][r["k1_id"]].float()).to(m.dtype)
                h0_emb = read_early_embeds(m, two_e, [1], site=0)
                h2_mix = (0.5 * key_h[2][r["k0_id"]].float() + 0.5 * key_h[2][r["k1_id"]].float()).to(m.dtype)
                h2_emb = read_early_embeds(m, two_e, [1], site=2)
                # Causal wrong control: superposition of two distractor keys (neither gold_k)
                h0_wrg = (0.5 * key_h[0][r["d0_id"]].float() + 0.5 * key_h[0][r["d1_id"]].float()).to(m.dtype)

                arms_obs["soft_b0_mix"].append(observe(forward_one(m, r["masked_ids"], [q_col], h0_mix, site=0), r))
                arms_obs["soft_b0_emb"].append(observe(forward_one(m, r["masked_ids"], [q_col], h0_emb, site=0), r))
                arms_obs["soft_b2_mix"].append(observe(forward_one(m, r["masked_ids"], [q_col], h2_mix, site=2), r))
                arms_obs["soft_b2_emb"].append(observe(forward_one(m, r["masked_ids"], [q_col], h2_emb, site=2), r))
                arms_obs["wrong_b0_mix"].append(observe(forward_one(m, r["masked_ids"], [q_col], h0_wrg, site=0), r))
            return {k: {"stats": score(rows, v), "obs": v} for k, v in arms_obs.items()}

        def eval_e2e_ambig(rows):
            """Real Step-1 ambiguous LFM3-1.7B forward -> full-vocab softmax(z1/T) @ E -> Step 2."""
            def enc(s):
                return tok.encode(s, add_special_tokens=False).ids

            step1_diag = []
            arms_obs = {
                k: [] for k in (
                    "hard_argmax_e2e",
                    "soft_b0_emb_T1", "soft_b0_emb_T2",
                    "soft_b2_emb_T1", "soft_b2_emb_T2",
                    "soft_b0_top2_T1", "soft_b0_top2_T2",
                    "wrong_e2e_b0_T2",
                )
            }
            # First run Step 1 once per counterfactual pair (identical Step 1 for world 0 & world 1!)
            s1_cache = {}
            pair_indices = sorted({r["pair_idx"] for r in rows})
            for pid in pair_indices:
                r0 = next(r for r in rows if r["pair_idx"] == pid)
                a, b = r0["s1_order"]
                s1_prompt = (
                    PRE
                    + "Two keys match tag X. Pick one matching key.\n"
                    + f"- X: {a}\n- X: {b}"
                    + POST
                    + "- X:"
                )
                s1_ids = enc(s1_prompt)
                assert s1_ids[0] == BOS and s1_ids.count(BOS) == 1
                z1 = forward_one(m, s1_ids)
                p_t1 = torch.softmax(z1, dim=-1)
                p_t2 = torch.softmax(z1 / 2.0, dim=-1)
                k0_id, k1_id = r0["k0_id"], r0["k1_id"]
                top1 = int(z1.argmax())
                ent1 = float(-(p_t1 * torch.log(p_t1.clamp_min(1e-12))).sum())
                ent2 = float(-(p_t2 * torch.log(p_t2.clamp_min(1e-12))).sum())
                step1_diag.append({
                    "pair_idx": pid,
                    "top1_id": top1,
                    "top1_is_k0": top1 == k0_id,
                    "top1_is_k1": top1 == k1_id,
                    "p_k0_T1": round(float(p_t1[k0_id]), 5),
                    "p_k1_T1": round(float(p_t1[k1_id]), 5),
                    "mass_k0k1_T1": round(float(p_t1[k0_id] + p_t1[k1_id]), 5),
                    "p_k0_T2": round(float(p_t2[k0_id]), 5),
                    "p_k1_T2": round(float(p_t2[k1_id]), 5),
                    "mass_k0k1_T2": round(float(p_t2[k0_id] + p_t2[k1_id]), 5),
                    "ent_T1": round(ent1, 4),
                    "ent_T2": round(ent2, 4),
                })
                # Full-vocab expected embeddings (ZERO shortlist!)
                e_t1 = (p_t1 @ emb.float()).to(m.dtype).unsqueeze(0)
                e_t2 = (p_t2 @ emb.float()).to(m.dtype).unsqueeze(0)
                two_t1 = torch.cat([bos_emb, e_t1], dim=0).unsqueeze(0)
                two_t2 = torch.cat([bos_emb, e_t2], dim=0).unsqueeze(0)
                # Top-2 renormalized mix of actual Step-1 top-2 tokens (no oracle knowledge of k0/k1!)
                t2_vals1, t2_idx1 = z1.topk(2)
                w1_top2 = torch.softmax(t2_vals1, dim=-1)
                h0_top2_t1 = (
                    w1_top2[0] * read_early_ids(m, [BOS, int(t2_idx1[0])], [1], site=0).float()
                    + w1_top2[1] * read_early_ids(m, [BOS, int(t2_idx1[1])], [1], site=0).float()
                ).to(m.dtype)
                w2_top2 = torch.softmax(t2_vals1 / 2.0, dim=-1)
                h0_top2_t2 = (
                    w2_top2[0] * read_early_ids(m, [BOS, int(t2_idx1[0])], [1], site=0).float()
                    + w2_top2[1] * read_early_ids(m, [BOS, int(t2_idx1[1])], [1], site=0).float()
                ).to(m.dtype)
                s1_cache[pid] = {
                    "top1": top1,
                    "b0_t1": read_early_embeds(m, two_t1, [1], site=0),
                    "b0_t2": read_early_embeds(m, two_t2, [1], site=0),
                    "b2_t1": read_early_embeds(m, two_t1, [1], site=2),
                    "b2_t2": read_early_embeds(m, two_t2, [1], site=2),
                    "top2_t1": h0_top2_t1,
                    "top2_t2": h0_top2_t2,
                }

            for idx_r, r in enumerate(rows):
                pid = r["pair_idx"]
                s1 = s1_cache[pid]
                # Wrong control: use Step-1 state from a cyclic-shifted pair
                other_pid = pair_indices[(pair_indices.index(pid) + 1) % len(pair_indices)]
                s1_wrong = s1_cache[other_pid]
                q_col = r["q_col"]
                hard_ids = r["masked_ids"][:-2] + [s1["top1"], r["masked_ids"][-1]]
                arms_obs["hard_argmax_e2e"].append(observe(forward_one(m, hard_ids), r))
                arms_obs["soft_b0_emb_T1"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["b0_t1"], site=0), r))
                arms_obs["soft_b0_emb_T2"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["b0_t2"], site=0), r))
                arms_obs["soft_b2_emb_T1"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["b2_t1"], site=2), r))
                arms_obs["soft_b2_emb_T2"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["b2_t2"], site=2), r))
                arms_obs["soft_b0_top2_T1"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["top2_t1"], site=0), r))
                arms_obs["soft_b0_top2_T2"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1["top2_t2"], site=0), r))
                arms_obs["wrong_e2e_b0_T2"].append(observe(forward_one(m, r["masked_ids"], [q_col], s1_wrong["b0_t2"], site=0), r))

            return {
                "step1_summary": {
                    "n_pairs": len(step1_diag),
                    "mean_mass_k0k1_T1": round(sum(x["mass_k0k1_T1"] for x in step1_diag) / len(step1_diag), 4),
                    "mean_min_prob_T1": round(sum(min(x["p_k0_T1"], x["p_k1_T1"]) for x in step1_diag) / len(step1_diag), 4),
                    "mean_min_prob_T2": round(sum(min(x["p_k0_T2"], x["p_k1_T2"]) for x in step1_diag) / len(step1_diag), 4),
                    "mean_ent_T1": round(sum(x["ent_T1"] for x in step1_diag) / len(step1_diag), 4),
                    "mean_ent_T2": round(sum(x["ent_T2"] for x in step1_diag) / len(step1_diag), 4),
                    "top1_valid_rate": round(sum(x["top1_is_k0"] or x["top1_is_k1"] for x in step1_diag) / len(step1_diag), 4),
                },
                "step1_rows": step1_diag,
                "arms": {k: {"stats": score(rows, v)} for k, v in arms_obs.items()},
            }

        if args.cpu:
            sub = dev_forms[0][:4]
            o_res = eval_oracle_superpos(sub)
            e_res = eval_e2e_ambig(sub)
            assert o_res["blank"]["stats"]["both_pairs"] == 0
            assert o_res["hard_1tok_commit_k0"]["stats"]["both_pairs"] == 0
            assert e_res["arms"]["hard_argmax_e2e"]["stats"]["both_pairs"] == 0
            out = {"mode": "cpu_preflight", "parity": parity, "seconds": round(time.monotonic() - t0, 3)}
            args.output.write_text(json.dumps(out, indent=2))
            print(now(), "A2 CPU PREFLIGHT PASS in", out["seconds"], "s", flush=True)
            return

        # GPU full run: select Step-2 form on dev visible_single_oracle only
        dev_screen = []
        for f_idx in range(2):
            vis_obs = [observe(forward_one(m, r["visible_ids"]), r) for r in dev_forms[f_idx]]
            dev_screen.append({"form": f_idx, "stats": score(dev_forms[f_idx], vis_obs)})
        choice = max(range(2), key=lambda i: (dev_screen[i]["stats"]["both_pairs"], dev_screen[i]["stats"]["correct_rows"], -i))
        print(now(), "A2 dev screen:", dev_screen, "choice=", choice, flush=True)

        dev_oracle = eval_oracle_superpos(dev_forms[choice])
        test_rows = test_forms[choice]
        test_oracle = eval_oracle_superpos(test_rows)
        for k, v in test_oracle.items():
            s = v["stats"]
            print(now(), f"[A2 oracle] {k:22s} both={s['both_pairs']:2d}/32 rows={s['correct_rows']:2d}/64 (w0={s['world0_correct']:2d}, w1={s['world1_correct']:2d}) in_tab_miss={s['in_table_misses']} out_miss={s['outside_misses']} ties={s['ties']}", flush=True)

        test_e2e = eval_e2e_ambig(test_rows)
        print(now(), "[A2 e2e step1]", test_e2e["step1_summary"], flush=True)
        for k, v in test_e2e["arms"].items():
            s = v["stats"]
            print(now(), f"[A2 e2e]    {k:22s} both={s['both_pairs']:2d}/32 rows={s['correct_rows']:2d}/64 (w0={s['world0_correct']:2d}, w1={s['world1_correct']:2d}) in_tab_miss={s['in_table_misses']} out_miss={s['outside_misses']}", flush=True)

        # Part 3: Alpha sweep on test (alpha * k0 + (1-alpha) * k1) for soft_b0_mix and soft_b2_mix
        alpha_sweep = {}
        for alpha in (0.5, 0.6, 0.7, 0.8, 0.9):
            obs_b0, obs_b2 = [], []
            for r in test_rows:
                q_col = r["q_col"]
                h0 = (alpha * key_h[0][r["k0_id"]].float() + (1.0 - alpha) * key_h[0][r["k1_id"]].float()).to(m.dtype)
                h2 = (alpha * key_h[2][r["k0_id"]].float() + (1.0 - alpha) * key_h[2][r["k1_id"]].float()).to(m.dtype)
                obs_b0.append(observe(forward_one(m, r["masked_ids"], [q_col], h0, site=0), r))
                obs_b2.append(observe(forward_one(m, r["masked_ids"], [q_col], h2, site=2), r))
            alpha_sweep[str(alpha)] = {
                "soft_b0_mix": score(test_rows, obs_b0),
                "soft_b2_mix": score(test_rows, obs_b2),
            }
            print(now(), f"[A2 alpha={alpha}] b0 both={alpha_sweep[str(alpha)]['soft_b0_mix']['both_pairs']}/32 (w0={alpha_sweep[str(alpha)]['soft_b0_mix']['world0_correct']}, w1={alpha_sweep[str(alpha)]['soft_b0_mix']['world1_correct']}) | b2 both={alpha_sweep[str(alpha)]['soft_b2_mix']['both_pairs']}/32 (w0={alpha_sweep[str(alpha)]['soft_b2_mix']['world0_correct']}, w1={alpha_sweep[str(alpha)]['soft_b2_mix']['world1_correct']})", flush=True)

        report = {
            "experiment": "track_a2_ambiguous_soft_bridge",
            "revision": REV,
            "device": torch.cuda.get_device_name(),
            "env": {"torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
            "parity": parity,
            "dev_screen": dev_screen,
            "chosen_form": choice,
            "dev_oracle": {k: v["stats"] for k, v in dev_oracle.items()},
            "test_oracle": {k: v["stats"] for k, v in test_oracle.items()},
            "test_e2e": test_e2e,
            "alpha_sweep": alpha_sweep,
            "seconds": round(time.monotonic() - t0, 3),
            "finished_at": now(),
        }
        args.output.write_text(json.dumps(report, indent=2))
        print(now(), "TRACK_A2_FINISHED sha256=", sha_bytes(args.output.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
