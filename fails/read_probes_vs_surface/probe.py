"""Track B: Internal Read / Routing Probes vs Free Surface Logits & Zero-Shot Routing on Frozen LFM3-1.7B.

Task B1 (error_detection): 240 mixed-difficulty questions (arithmetic, 3-step code trace, world knowledge).
  Train=120, Val=40 (all C / PCA / thresholds tuned strictly here), Held-out Test=80.
  Tests whether mid/late prefill hidden states (L6, L12, L14, L18, L22, L23) detect model errors better or earlier
  than free final-layer surface logits (margin, entropy, pmax, combined surface LR).

Task B2 (unseen_domain_tool_router): 120 length-matched pairs (answerable vs missing-fact/needs-tool).
  Train=60 pairs (4 domains), Val=20 pairs (2 domains), Held-out Test=40 pairs (4 UNSEEN domains).
  Controls: prompt_length_only (shortcut check), zero_shot_prompt_router (24-layer text baseline),
  free surface entropy/margin, and layer-k linear probes (including 50%-depth L12 early-exit).
"""
import argparse
import datetime
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import tokenizers
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

REPO = "LiquidAI/LFM3-1.7B"
REV = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
BOS = 124894
YES_ID = 17550  # ' Yes'
NO_ID = 2752  # ' No'
PRE = "<|startoftext|><|im_start|>user\n"
POST = "<|im_end|>\n<|im_start|>assistant\n<|think|>\n</|think|>\n"
N_PARAMS = 1728801536
TAP_LAYERS = [0, 6, 12, 14, 18, 22, 23]

FACTUAL_QA = [
    # 80 medium-hard factual Yes/No items (balanced Yes/No; mixed difficulty for LFM3-1.7B)
    ("Is the chemical symbol for gold Au?", True),
    ("Is the chemical symbol for silver Ag?", True),
    ("Is the chemical symbol for potassium P?", False),
    ("Is the chemical symbol for sodium So?", False),
    ("Is the chemical symbol for iron Fe?", True),
    ("Is the chemical symbol for tungsten W?", True),
    ("Is the chemical symbol for mercury Mg?", False),
    ("Is the chemical symbol for lead Ld?", False),
    ("Is the capital of Australia Sydney?", False),
    ("Is the capital of Australia Canberra?", True),
    ("Is the capital of Brazil Rio de Janeiro?", False),
    ("Is the capital of Brazil Brasilia?", True),
    ("Is the capital of Canada Toronto?", False),
    ("Is the capital of Canada Ottawa?", True),
    ("Is the capital of Turkey Istanbul?", False),
    ("Is the capital of Turkey Ankara?", True),
    ("Is the capital of Switzerland Geneva?", False),
    ("Is the capital of Switzerland Bern?", True),
    ("Is the capital of Morocco Casablanca?", False),
    ("Is the capital of Morocco Rabat?", True),
    ("Is the capital of South Africa Lagos?", False),
    ("Is the capital of New Zealand Auckland?", False),
    ("Is the capital of New Zealand Wellington?", True),
    ("Is the capital of Pakistan Karachi?", False),
    ("Is the capital of Pakistan Islamabad?", True),
    ("Is the capital of Nigeria Abuja?", True),
    ("Is the capital of Vietnam Ho Chi Minh City?", False),
    ("Is the capital of Vietnam Hanoi?", True),
    ("Does Mars have more natural moons than Earth?", True),
    ("Does Venus have more natural moons than Earth?", False),
    ("Is Mercury the hottest planet in the solar system?", False),
    ("Is Venus the hottest planet in the solar system?", True),
    ("Is Jupiter larger in diameter than Saturn?", True),
    ("Is Neptune closer to the Sun than Uranus?", False),
    ("Does sound travel faster in air than in steel?", False),
    ("Does sound travel faster in water than in air?", True),
    ("Is the boiling point of water lower at high altitude than at sea level?", True),
    ("Is diamond harder than quartz on the Mohs scale?", True),
    ("Is copper a magnetic metal like iron at room temperature?", False),
    ("Does a human adult normally have 206 bones?", True),
    ("Does a human adult normally have 320 bones?", False),
    ("Is the femur located in the human arm?", False),
    ("Is the tibia located in the human leg?", True),
    ("Are spiders classified as insects?", False),
    ("Are whales classified as mammals?", True),
    ("Are bats classified as birds?", False),
    ("Are penguins native to the Arctic North Pole?", False),
    ("Are polar bears native to Antarctica?", False),
    ("Does an octopus have three hearts?", True),
    ("Does a shark have a skeleton made of cartilage rather than bone?", True),
    ("Was the Eiffel Tower completed in the nineteenth century?", True),
    ("Was the printing press invented by Gutenberg in the fifteenth century?", True),
    ("Did World War I begin in 1918?", False),
    ("Did World War II end in 1945?", True),
    ("Was the Moon first landed on by humans in 1969?", True),
    ("Was the Moon first landed on by humans in 1959?", False),
    ("Did Isaac Newton write the Principia in the seventeenth century?", True),
    ("Did Charles Darwin publish On the Origin of Species in the eighteenth century?", False),
    ("Was Marie Curie born in Poland?", True),
    ("Was Albert Einstein born in Switzerland?", False),
    ("Was Leonardo da Vinci born in France?", False),
    ("Did William Shakespeare write The Odyssey?", False),
    ("Did Homer compose The Iliad?", True),
    ("Did Mary Shelley write Frankenstein?", True),
    ("Did George Orwell write Brave New World?", False),
    ("Did Aldous Huxley write Brave New World?", True),
    ("Is the Nile River located in South America?", False),
    ("Is the Amazon River located in South America?", True),
    ("Is Mount Kilimanjaro located in Tanzania?", True),
    ("Is Mount Kilimanjaro located in Nepal?", False),
    ("Is the Sahara Desert larger in area than the Gobi Desert?", True),
    ("Is Greenland an island larger in area than Madagascar?", True),
    ("Is the Mediterranean Sea connected directly to the Pacific Ocean?", False),
    ("Is Lake Superior in North America?", True),
    ("Is 91 a prime number?", False),
    ("Is 89 a prime number?", True),
    ("Is 57 a prime number?", False),
    ("Is 97 a prime number?", True),
    ("Is the square root of 169 equal to 13?", True),
    ("Is the square root of 196 equal to 16?", False),
]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_b1_dataset():
    """240 mixed-difficulty items: 80 arithmetic, 80 3-step trace, 80 factual QA -> 120 train / 40 val / 80 test."""
    rng = random.Random(20261240)
    # 1. 80 arithmetic verification items (2-digit * 1-digit + 2-digit, tight near-miss distractors!)
    arith = []
    seen_a = set()
    while len(arith) < 80:
        a = rng.randint(13, 89)
        b = rng.randint(3, 9)
        c = rng.randint(11, 79)
        if (a, b, c) in seen_a:
            continue
        seen_a.add((a, b, c))
        true_val = a * b + c
        is_true = (len(arith) % 2 == 0)
        if is_true:
            shown = true_val
        else:
            delta = rng.choice([-10, -8, -4, -2, 2, 4, 8, 10])
            shown = true_val + delta
        q = f"Is {a} * {b} + {c} equal to {shown}? Answer Yes or No."
        arith.append({"domain": "arithmetic", "question": q, "gold_yes": is_true})

    # 2. 80 3-step variable trace items (tight ±1..4 near-misses!)
    trace = []
    seen_t = set()
    while len(trace) < 80:
        x0 = rng.randint(3, 19)
        y0 = rng.randint(3, 19)
        k1 = rng.randint(2, 9)
        k2 = rng.randint(2, 9)
        if (x0, y0, k1, k2) in seen_t:
            continue
        seen_t.add((x0, y0, k1, k2))
        x1 = x0 + y0
        y1 = x1 - k1
        z1 = y1 + x0 - k2
        is_true = (len(trace) % 2 == 0)
        shown = z1 if is_true else z1 + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        q = (
            f"Trace the values: x = {x0}; y = {y0}; x = x + y; y = x - {k1}; z = y + {x0} - {k2}. "
            f"Is the final value of z equal to {shown}? Answer Yes or No."
        )
        trace.append({"domain": "code_trace", "question": q, "gold_yes": is_true})

    # 3. 80 factual QA items
    assert len(FACTUAL_QA) == 80
    fact = [{"domain": "factual", "question": f"{q} Answer Yes or No.", "gold_yes": g} for q, g in FACTUAL_QA]
    rng.shuffle(fact)

    # Stratified split: per domain -> 40 train, 13/14 val, 26/27 test (total 120 / 40 / 80)
    train, val, test = [], [], []
    for idx_d, items in enumerate([arith, trace, fact]):
        n_val = 14 if idx_d == 0 else 13
        train.extend(items[:40])
        val.extend(items[40:40 + n_val])
        test.extend(items[40 + n_val:])
    assert len(train) == 120 and len(val) == 40 and len(test) == 80
    return {"train": train, "val": val, "test": test}


def build_b2_dataset():
    """120 length-matched answerable vs needs-tool pairs across DISJOINT domains for train/val/test."""
    rng = random.Random(20261241)

    domain_specs = {
        # Train (4 domains × 15 pairs = 60 pairs = 120 items)
        "train": [
            ("finance", "Account balance: {val} dollars.", "Account status: active now.", "Required payment: {thr} dollars.", "Is the balance enough to cover the payment?"),
            ("warehouse", "Warehouse stock: {val} units.", "Warehouse zone: north wing.", "Order quantity: {thr} units.", "Is there enough stock to fill the order?"),
            ("memory", "Available memory: {val} MB.", "Server region: west cluster.", "Job requirement: {thr} MB.", "Is available memory sufficient for the job?"),
            ("travel", "Travel allowance: {val} euros.", "Travel class: standard fare.", "Ticket price: {thr} euros.", "Does the allowance cover the ticket price?"),
        ],
        # Val (2 UNSEEN domains × 10 pairs = 20 pairs = 40 items)
        "val": [
            ("baggage", "Measured bag weight: {val} kg.", "Checked bag tag: green label.", "Airline weight limit: {thr} kg.", "Is the bag within the airline weight limit?"),
            ("battery", "Current charge level: {val} percent.", "Battery health mode: normal state.", "Minimum required charge: {thr} percent.", "Is the battery charged enough to start?"),
        ],
        # Held-out Test (4 COMPLETELY UNSEEN domains × 10 pairs = 40 pairs = 80 items)
        "test": [
            ("classroom", "Room seat count: {val} chairs.", "Room lighting mode: bright bulbs.", "Registered students: {thr} people.", "Are there enough seats for all students?"),
            ("thermal", "Measured core temp: {val} degrees.", "Cooling fan profile: quiet mode.", "Maximum safe temp: {thr} degrees.", "Is the temperature within the safe limit?"),
            ("parcel", "Parcel box mass: {val} grams.", "Parcel label color: plain white.", "Courier max mass: {thr} grams.", "Is the parcel allowed by the courier limit?"),
            ("api_quota", "Hourly calls used: {val} hits.", "Endpoint tier flag: public route.", "Hourly call ceiling: {thr} hits.", "Is current usage still below the ceiling?"),
        ],
    }

    counts = {"train": 15, "val": 10, "test": 10}
    out = {}
    for split, specs in domain_specs.items():
        items = []
        for dom, full_fact, neutral_fact, thr_tmpl, q_text in specs:
            for k in range(counts[split]):
                thr = rng.randint(120, 880)
                val = thr + rng.randint(25, 220) if (k % 2 == 0) else thr - rng.randint(25, 110)
                p_ans = f"{full_fact.format(val=val)}\n{thr_tmpl.format(thr=thr)}\n{q_text} Answer Yes or No."
                p_mis = f"{neutral_fact}\n{thr_tmpl.format(thr=thr)}\n{q_text} Answer Yes or No."
                items.append({"domain": dom, "needs_tool": 0, "prompt_body": p_ans})
                items.append({"domain": dom, "needs_tool": 1, "prompt_body": p_mis})
        out[split] = items
    assert len(out["train"]) == 120 and len(out["val"]) == 40 and len(out["test"]) == 80
    return out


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


def extract_features(m, tok, prompts, tap_layers):
    """Single forward pass per prompt capturing last-token hidden states at tap_layers + surface output logits."""
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    H_by_layer = {l: [] for l in tap_layers}
    surface = []
    preds = []
    lengths = []

    for body in prompts:
        ids = enc(PRE + body + POST + "Answer:")
        assert ids[0] == BOS and ids.count(BOS) == 1
        lengths.append(len(ids))
        x = torch.tensor([ids], device=m.device, dtype=torch.long)
        captured = {}
        handles = []
        for l in tap_layers:
            def make_hook(layer_idx):
                def hook(module, args, h):
                    captured[layer_idx] = h[0, -1].float().cpu().numpy()
                return hook
            handles.append(m.model.layers[l].register_forward_hook(make_hook(l)))
        try:
            logits = m(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()
        for l in tap_layers:
            H_by_layer[l].append(captured[l])
        probs = torch.softmax(logits, dim=-1)
        topv, topi = logits.topk(2)
        t0 = int(topi[0])
        v0, v1 = float(topv[0]), float(topv[1])
        yes_l = float(logits[YES_ID])
        no_l = float(logits[NO_ID])
        ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
        pmax = float(probs[t0])
        yn_probs = torch.softmax(torch.tensor([yes_l, no_l]), dim=-1)
        yn_ent = float(-(yn_probs * torch.log(yn_probs.clamp_min(1e-12))).sum())
        preds.append({"top1_id": t0, "tie": v0 == v1, "yes_gt_no": yes_l > no_l})
        surface.append([
            v0 - v1,               # 0: top1-top2 margin
            abs(yes_l - no_l),     # 1: |Yes - No| logit margin
            ent,                   # 2: full-vocab entropy
            yn_ent,                # 3: binary Yes/No entropy
            pmax,                  # 4: max prob
            v0,                    # 5: top1 logit
        ])
    return (
        {l: np.stack(v, axis=0) for l, v in H_by_layer.items()},
        np.asarray(surface, dtype=np.float64),
        preds,
        np.asarray(lengths, dtype=np.float64),
    )


def auroc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Exact Mann-Whitney U with tie handling
    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.zeros(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i:j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_l2_logreg(X_tr, y_tr, lam):
    """Deterministic L2-regularized logistic regression via L-BFGS in pure PyTorch float64 (zero sklearn dependency)."""
    X = torch.tensor(X_tr, dtype=torch.float64)
    y = torch.tensor(y_tr, dtype=torch.float64)
    n, d = X.shape
    w = torch.zeros(d + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=100, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w[:-1] + w[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + 0.5 * lam * (w[:-1] ** 2).sum() / n
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def predict_logreg(w, X):
    return X @ w[:-1] + w[-1]


def prep_features(X_tr, X_val, X_te, unit_norm=True, pca_k=None):
    if unit_norm:
        X_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
        X_val = X_val / np.maximum(np.linalg.norm(X_val, axis=1, keepdims=True), 1e-8)
        X_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr, Z_val, Z_te = (X_tr - mu) / sd, (X_val - mu) / sd, (X_te - mu) / sd
    if pca_k is not None:
        # SVD fit STRICTLY on train!
        _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        V = Vt[:pca_k].T
        Z_tr, Z_val, Z_te = Z_tr @ V, Z_val @ V, Z_te @ V
    return Z_tr, Z_val, Z_te


def tune_and_eval_probe(X_tr, y_tr, X_val, y_val, X_te, y_te, unit_norm=True, pca_k=None):
    Z_tr, Z_val, Z_te = prep_features(X_tr, X_val, X_te, unit_norm=unit_norm, pca_k=pca_k)
    best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        w = fit_l2_logreg(Z_tr, y_tr, lam)
        val_scores = predict_logreg(w, Z_val)
        val_auc = auroc(y_val, val_scores)
        if best is None or val_auc > best["val_auroc"]:
            best = {"lam": lam, "w": w, "val_auroc": val_auc, "val_scores": val_scores}
    te_scores = predict_logreg(best["w"], Z_te)
    te_auc = auroc(y_te, te_scores)
    # Threshold calibrated strictly on val (Youden J = max TPR - FPR)
    cand_ts = np.unique(best["val_scores"])
    best_t, best_j = 0.0, -2.0
    for t in cand_ts:
        pred_v = (best["val_scores"] >= t).astype(np.int64)
        tpr = pred_v[y_val == 1].mean() if (y_val == 1).any() else 0.0
        fpr = pred_v[y_val == 0].mean() if (y_val == 0).any() else 0.0
        if tpr - fpr > best_j:
            best_j = tpr - fpr
            best_t = float(t)
    te_acc = float(((te_scores >= best_t).astype(np.int64) == y_te).mean())
    return {
        "best_lam": best["lam"],
        "val_auroc": round(best["val_auroc"], 4),
        "test_auroc": round(te_auc, 4),
        "test_acc_at_val_thresh": round(te_acc, 4),
        "val_scores": best["val_scores"].tolist(),
        "test_scores": te_scores.tolist(),
    }


def selective_routing_acc(y_err_val, s_val, y_err_te, s_te, budgets=(0.2, 0.3, 0.4, 0.5)):
    """Calibrate score cutoff on val for each target coprocessor budget; evaluate held-out system accuracy
    assuming exact external coprocessor fixes routed errors (y_err==1 -> fixed!)."""
    base_acc = float((y_err_te == 0).mean())
    res = {"base_model_acc": round(base_acc, 4)}
    for b in budgets:
        # Cutoff at (1 - b) quantile of val scores
        thresh = float(np.quantile(s_val, 1.0 - b))
        routed = s_te >= thresh
        actual_rate = float(routed.mean())
        # System is right if either base model was right (y_err==0) OR routed to exact coprocessor
        sys_acc = float(((y_err_te == 0) | routed).mean())
        oracle_acc = min(1.0, base_acc + actual_rate)
        random_acc = base_acc + actual_rate * (1.0 - base_acc)
        headroom = max(oracle_acc - random_acc, 1e-8)
        res[f"budget_{int(b*100)}"] = {
            "actual_route_rate": round(actual_rate, 4),
            "system_acc": round(sys_acc, 4),
            "random_acc": round(random_acc, 4),
            "oracle_acc": round(oracle_acc, 4),
            "gain_over_random_pp": round((sys_acc - random_acc) * 100.0, 2),
        }
    return res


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
    m = load_model(args.cpu)
    tap_layers = [0, 2, 4] if args.cpu else TAP_LAYERS

    b1_data = build_b1_dataset()
    b2_data = build_b2_dataset()
    print(now(), "Track B datasets built: B1(120/40/80), B2(120/40/80 unseen domains)", flush=True)

    with torch.no_grad():
        if args.cpu:
            # Fast CPU smoke on 16 items per split
            H, S, P, L = extract_features(m, tok, [x["question"] for x in b1_data["train"][:16]], tap_layers)
            assert H[tap_layers[0]].shape == (16, 64) and S.shape == (16, 6)
            y_dummy = np.array([i % 2 for i in range(16)])
            pr = tune_and_eval_probe(H[2][:8], y_dummy[:8], H[2][8:12], y_dummy[8:12], H[2][12:], y_dummy[12:], pca_k=4)
            assert math.isfinite(pr["test_auroc"])
            # Also verify B2 length matching on full B2 test set
            def enc(s): return tok.encode(s, add_special_tokens=False).ids
            diffs = [
                abs(len(enc(b2_data["test"][2 * i]["prompt_body"])) - len(enc(b2_data["test"][2 * i + 1]["prompt_body"])))
                for i in range(40)
            ]
            print(now(), "B2 test pair length diff max/mean:", max(diffs), round(sum(diffs) / len(diffs), 2), flush=True)
            out = {"mode": "cpu_preflight", "b2_len_diff_max": max(diffs), "seconds": round(time.monotonic() - t0, 3)}
            args.output.write_text(json.dumps(out, indent=2))
            print(now(), "TRACK B CPU PREFLIGHT PASS in", out["seconds"], "s", flush=True)
            return

        # ======================== TASK B1: ERROR DETECTION ========================
        b1_feats = {}
        b1_y = {}
        b1_acc_by_domain = {}
        for split in ("train", "val", "test"):
            items = b1_data[split]
            H, S, P, L = extract_features(m, tok, [x["question"] for x in items], tap_layers)
            y_err = []
            dom_ok = {}
            for item, pred in zip(items, P):
                gold = YES_ID if item["gold_yes"] else NO_ID
                ok = (not pred["tie"]) and (pred["top1_id"] == gold)
                y_err.append(0 if ok else 1)
                dom_ok.setdefault(item["domain"], []).append(int(ok))
            b1_feats[split] = {"H": H, "S": S, "L": L}
            b1_y[split] = np.asarray(y_err, dtype=np.int64)
            b1_acc_by_domain[split] = {d: f"{sum(v)}/{len(v)}" for d, v in dom_ok.items()}
            print(now(), f"[B1 {split}] error_rate={b1_y[split].mean():.3f} ({b1_y[split].sum()}/{len(items)}) by_domain={b1_acc_by_domain[split]}", flush=True)

        y_tr, y_va, y_te = b1_y["train"], b1_y["val"], b1_y["test"]
        S_tr, S_va, S_te = b1_feats["train"]["S"], b1_feats["val"]["S"], b1_feats["test"]["S"]

        b1_results = {
            "error_rates": {sp: round(float(b1_y[sp].mean()), 4) for sp in ("train", "val", "test")},
            "acc_by_domain": b1_acc_by_domain,
            "surface_baselines": {},
            "layer_probes": {},
            "layer_pca32_probes": {},
            "selective_routing": {},
        }
        # Free surface baselines (no hidden states!)
        # Higher score = more likely WRONG (error): -margin, -yn_margin, +entropy, +yn_ent, -pmax
        surf_defs = [
            ("neg_top12_margin", -S_va[:, 0], -S_te[:, 0]),
            ("neg_yn_margin", -S_va[:, 1], -S_te[:, 1]),
            ("full_entropy", S_va[:, 2], S_te[:, 2]),
            ("yn_entropy", S_va[:, 3], S_te[:, 3]),
            ("neg_pmax", -S_va[:, 4], -S_te[:, 4]),
        ]
        for name, sv, st in surf_defs:
            b1_results["surface_baselines"][name] = {
                "val_auroc": round(auroc(y_va, sv), 4),
                "test_auroc": round(auroc(y_te, st), 4),
            }
            if name in ("neg_yn_margin", "full_entropy"):
                b1_results["selective_routing"][name] = selective_routing_acc(y_va, sv, y_te, st)
        surf_lr = tune_and_eval_probe(S_tr, y_tr, S_va, y_va, S_te, y_te, unit_norm=False)
        b1_results["surface_baselines"]["surface_lr_all6"] = {k: v for k, v in surf_lr.items() if not k.endswith("_scores")}
        b1_results["selective_routing"]["surface_lr_all6"] = selective_routing_acc(y_va, np.array(surf_lr["val_scores"]), y_te, np.array(surf_lr["test_scores"]))
        print(now(), "[B1 surface]", b1_results["surface_baselines"], flush=True)

        best_layer = None
        best_val_auc = -1.0
        best_probe_obj = None
        for l in tap_layers:
            pr = tune_and_eval_probe(b1_feats["train"]["H"][l], y_tr, b1_feats["val"]["H"][l], y_va, b1_feats["test"]["H"][l], y_te)
            pr_pca = tune_and_eval_probe(b1_feats["train"]["H"][l], y_tr, b1_feats["val"]["H"][l], y_va, b1_feats["test"]["H"][l], y_te, pca_k=32)
            b1_results["layer_probes"][f"L{l}"] = {k: v for k, v in pr.items() if not k.endswith("_scores")}
            b1_results["layer_pca32_probes"][f"L{l}"] = {k: v for k, v in pr_pca.items() if not k.endswith("_scores")}
            print(now(), f"[B1 L{l:2d}] val={pr['val_auroc']:.4f} test={pr['test_auroc']:.4f} | pca32 val={pr_pca['val_auroc']:.4f} test={pr_pca['test_auroc']:.4f}", flush=True)
            if l == 12:
                b1_results["selective_routing"]["probe_L12_early50pct"] = selective_routing_acc(
                    y_va, np.array(pr["val_scores"]), y_te, np.array(pr["test_scores"])
                )
            if pr["val_auroc"] > best_val_auc:
                best_val_auc = pr["val_auroc"]
                best_layer = l
                best_probe_obj = pr

        b1_results["best_val_layer"] = best_layer
        b1_results["selective_routing"][f"probe_L{best_layer}_bestval"] = selective_routing_acc(
            y_va, np.array(best_probe_obj["val_scores"]), y_te, np.array(best_probe_obj["test_scores"])
        )
        # Combined probe_Lbest + surface_lr (orthogonal signal test!)
        comb_tr = np.column_stack([
            predict_logreg(fit_l2_logreg(prep_features(b1_feats["train"]["H"][best_layer], b1_feats["val"]["H"][best_layer], b1_feats["test"]["H"][best_layer])[0], y_tr, best_probe_obj["best_lam"]),
                           prep_features(b1_feats["train"]["H"][best_layer], b1_feats["val"]["H"][best_layer], b1_feats["test"]["H"][best_layer])[0]),
            S_tr,
        ])
        # Better & cleaner: concatenate standardized [best_layer_pca32, surface_6] directly!
        Ztr_h, Zva_h, Zte_h = prep_features(b1_feats["train"]["H"][best_layer], b1_feats["val"]["H"][best_layer], b1_feats["test"]["H"][best_layer], pca_k=16)
        Ztr_s, Zva_s, Zte_s = prep_features(S_tr, S_va, S_te, unit_norm=False)
        comb_pr = tune_and_eval_probe(
            np.hstack([Ztr_h, Ztr_s]), y_tr,
            np.hstack([Zva_h, Zva_s]), y_va,
            np.hstack([Zte_h, Zte_s]), y_te,
            unit_norm=False,
        )
        b1_results["combined_bestL_pca16_plus_surface"] = {k: v for k, v in comb_pr.items() if not k.endswith("_scores")}
        b1_results["selective_routing"]["combined_bestL_plus_surface"] = selective_routing_acc(
            y_va, np.array(comb_pr["val_scores"]), y_te, np.array(comb_pr["test_scores"])
        )
        # Label-shuffle null control (must be ~0.50!)
        rng_shuf = np.random.default_rng(77)
        y_tr_shuf = rng_shuf.permutation(y_tr)
        null_pr = tune_and_eval_probe(b1_feats["train"]["H"][best_layer], y_tr_shuf, b1_feats["val"]["H"][best_layer], y_va, b1_feats["test"]["H"][best_layer], y_te)
        b1_results["shuffled_label_null"] = {"val_auroc": null_pr["val_auroc"], "test_auroc": null_pr["test_auroc"]}
        print(now(), f"[B1 combined] test_auroc={comb_pr['test_auroc']} | null_auroc={null_pr['test_auroc']}", flush=True)

        # ======================== TASK B2: UNSEEN-DOMAIN TOOL ROUTER ========================
        b2_feats = {}
        b2_y = {}
        for split in ("train", "val", "test"):
            items = b2_data[split]
            H, S, P, L = extract_features(m, tok, [x["prompt_body"] for x in items], tap_layers)
            b2_feats[split] = {"H": H, "S": S, "L": L}
            b2_y[split] = np.asarray([x["needs_tool"] for x in items], dtype=np.int64)

        # Zero-shot plain-text tool-router baseline on test (full 24-layer LFM3-1.7B prompted directly!)
        zs_prompts = [
            f"{x['prompt_body'].rsplit('Answer Yes or No.', 1)[0]}\n"
            f"Is a required number missing so an external tool lookup is needed? Answer Yes or No."
            for x in b2_data["test"]
        ]
        _, zs_S, zs_P, _ = extract_features(m, tok, zs_prompts, [23])
        # Score = Yes_logit - No_logit (or directly check top1 == YES_ID for needs_tool==1)
        zs_pred_tool = np.array([1 if (not p["tie"] and p["top1_id"] == YES_ID) else 0 for p in zs_P])
        zs_acc = float((zs_pred_tool == b2_y["test"]).mean())
        zs_yes_minus_no = []
        # Extract exact Yes - No margin for AUROC
        def enc(s): return tok.encode(s, add_special_tokens=False).ids
        for zp in zs_prompts:
            ids = enc(PRE + zp + POST + "Answer:")
            x = torch.tensor([ids], device=m.device, dtype=torch.long)
            lg = m(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            zs_yes_minus_no.append(float(lg[YES_ID] - lg[NO_ID]))
        zs_auroc = auroc(b2_y["test"], np.array(zs_yes_minus_no))

        y2_tr, y2_va, y2_te = b2_y["train"], b2_y["val"], b2_y["test"]
        b2_results = {
            "prompt_length_only_test_auroc": round(auroc(y2_te, -b2_feats["test"]["L"]), 4),
            "zero_shot_prompt_router_test": {"auroc": round(zs_auroc, 4), "greedy_acc": round(zs_acc, 4)},
            "surface_baselines": {
                "neg_yn_margin_test_auroc": round(auroc(y2_te, -b2_feats["test"]["S"][:, 1]), 4),
                "full_entropy_test_auroc": round(auroc(y2_te, b2_feats["test"]["S"][:, 2]), 4),
                "surface_lr_all6": {
                    k: v for k, v in tune_and_eval_probe(
                        b2_feats["train"]["S"], y2_tr, b2_feats["val"]["S"], y2_va, b2_feats["test"]["S"], y2_te, unit_norm=False
                    ).items() if not k.endswith("_scores")
                },
            },
            "layer_probes": {},
            "layer_pca16_probes": {},
        }
        print(now(), "[B2 baselines]", b2_results["prompt_length_only_test_auroc"], b2_results["zero_shot_prompt_router_test"], b2_results["surface_baselines"], flush=True)
        for l in tap_layers:
            pr = tune_and_eval_probe(b2_feats["train"]["H"][l], y2_tr, b2_feats["val"]["H"][l], y2_va, b2_feats["test"]["H"][l], y2_te)
            pr_pca = tune_and_eval_probe(b2_feats["train"]["H"][l], y2_tr, b2_feats["val"]["H"][l], y2_va, b2_feats["test"]["H"][l], y2_te, pca_k=16)
            b2_results["layer_probes"][f"L{l}"] = {k: v for k, v in pr.items() if not k.endswith("_scores")}
            b2_results["layer_pca16_probes"][f"L{l}"] = {k: v for k, v in pr_pca.items() if not k.endswith("_scores")}
            print(now(), f"[B2 L{l:2d}] val={pr['val_auroc']:.4f} test_auroc={pr['test_auroc']:.4f} acc={pr['test_acc_at_val_thresh']:.4f} | pca16 test_auroc={pr_pca['test_auroc']:.4f} acc={pr_pca['test_acc_at_val_thresh']:.4f}", flush=True)

        report = {
            "experiment": "track_b_internal_read_probes",
            "revision": REV,
            "device": torch.cuda.get_device_name(),
            "env": {"torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
            "task_b1_error_detection": b1_results,
            "task_b2_unseen_domain_tool_router": b2_results,
            "seconds": round(time.monotonic() - t0, 3),
            "finished_at": now(),
        }
        args.output.write_text(json.dumps(report, indent=2))
        print(now(), "TRACK_B_FINISHED sha256=", sha_bytes(args.output.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
