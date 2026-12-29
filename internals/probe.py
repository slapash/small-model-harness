"""Early-read features, trainable probes and matched controls."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

L2_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
REL_CLASSES = ("eligible", "ineligible", "unresolved")


@dataclass(frozen=True)
class ImmutableFeatureRecord:
    """Written BEFORE joining any future labels or outcomes."""

    row_id: str
    family: str
    prefix_digest: str
    site: str
    t: int
    lexical_feat: tuple[float, ...]  # mention order/count/status in generated prefix
    logit_feat: tuple[float, ...]  # top1, top2, margin, entropy trajectory up to t
    embed_feat: tuple[
        float, ...
    ]  # pooled/last embed_tokens vector (low-dim projected or full)
    prefill_feat: tuple[float, ...]  # t=0 hidden vector at this site
    live_hidden_feat: tuple[float, ...]  # t=t hidden vector at this site
    span_feats: tuple[
        tuple[float, ...], ...
    ]  # per-candidate entity span vectors (K, d_span)
    record_digest: str


def make_feature_record(
    row_id: str,
    family: str,
    prefix_digest: str,
    site: str,
    t: int,
    lexical_feat: Sequence[float],
    logit_feat: Sequence[float],
    embed_feat: Sequence[float],
    prefill_feat: Sequence[float],
    live_hidden_feat: Sequence[float],
    span_feats: Sequence[Sequence[float]],
) -> ImmutableFeatureRecord:
    fields = dict(
        row_id=row_id,
        family=family,
        prefix_digest=prefix_digest,
        site=site,
        t=t,
        lexical_feat=tuple(float(x) for x in lexical_feat),
        logit_feat=tuple(float(x) for x in logit_feat),
        embed_feat=tuple(float(x) for x in embed_feat),
        prefill_feat=tuple(float(x) for x in prefill_feat),
        live_hidden_feat=tuple(float(x) for x in live_hidden_feat),
        span_feats=tuple(tuple(float(v) for v in sp) for sp in span_feats),
    )
    payload = json.dumps(fields, sort_keys=True, allow_nan=False).encode("utf-8")
    return ImmutableFeatureRecord(
        **fields, record_digest=hashlib.sha256(payload).hexdigest()
    )


def extract_lexical_prefix_features(
    gen_token_texts: Sequence[str],
    candidate_entities: Sequence[str],
    candidate_aliases: Sequence[str],
    at_step: int,
) -> list[float]:
    """Equal-prefix lexical baseline features: mention counts, first-mention order, think status."""
    prefix = "".join(gen_token_texts[:at_step])
    feats: list[float] = [
        float(at_step),
        float(len(prefix)),
        1.0 if "</think>" in prefix else 0.0,
    ]
    for ent in candidate_entities:
        cnt = prefix.lower().count(ent.lower())
        pos = prefix.lower().find(ent.lower())
        feats.extend(
            [float(cnt), -1.0 if pos < 0 else float(pos) / max(len(prefix), 1)]
        )
    for al in candidate_aliases:
        cnt = prefix.count(al)
        feats.append(float(cnt))
    return feats


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (X - mu) / sd, mu, sd


def _standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


class LinearMulticlassProbe:
    """Fast deterministic pure-NumPy L2-regularized multinomial logistic regression (GD + momentum)."""

    def __init__(
        self, n_classes: int, reg: float = 1.0, steps: int = 250, lr: float = 0.2
    ):
        self.n_classes = n_classes
        self.reg = reg
        self.steps = steps
        self.lr = lr
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearMulticlassProbe:
        Xn, self.mu, self.sd = _standardize_fit(X.astype(np.float64))
        n, d = Xn.shape
        # Scale step size safely for high-dim inputs
        scale = 1.0 / np.sqrt(max(d, 1))
        Xn = Xn * scale
        self.sd = self.sd / scale

        W = np.zeros((d, self.n_classes), dtype=np.float64)
        b = np.zeros(self.n_classes, dtype=np.float64)
        Y = np.eye(self.n_classes, dtype=np.float64)[y.astype(np.int64)]
        vW = np.zeros_like(W)
        vb = np.zeros_like(b)
        for _ in range(self.steps):
            P = _softmax(Xn @ W + b)
            diff = (P - Y) / max(n, 1)
            gW = Xn.T @ diff + self.reg * W
            gb = diff.sum(axis=0)
            vW = 0.8 * vW - self.lr * gW
            vb = 0.8 * vb - self.lr * gb
            W += vW
            b += vb
        self.W = W
        self.b = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xn = _standardize_apply(X.astype(np.float64), self.mu, self.sd)
        return _softmax(Xn @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=-1)


class SharedCandidateScorer:
    """Alias-invariant shared linear scorer over candidate spans: scores [q, span_k, q * span_k]."""

    def __init__(self, reg: float = 1.0, steps: int = 250, lr: float = 0.2):
        self.reg = reg
        self.steps = steps
        self.lr = lr
        self.w: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    @staticmethod
    def _pair_features(Q: np.ndarray, S: np.ndarray) -> np.ndarray:
        # Q: (N, dq), S: (N, K, ds) -> project/align common dim m = min(dq, ds) for elementwise product
        n, k, ds = S.shape
        dq = Q.shape[1]
        m = min(dq, ds)
        Q_exp = np.broadcast_to(Q[:, None, :], (n, k, dq))
        prod = Q_exp[:, :, :m] * S[:, :, :m]
        return np.concatenate([Q_exp, S, prod], axis=-1)  # (N, K, dq + ds + m)

    def fit(self, Q: np.ndarray, S: np.ndarray, y: np.ndarray) -> SharedCandidateScorer:
        F = self._pair_features(Q.astype(np.float64), S.astype(np.float64))
        n, k, d = F.shape
        flat = F.reshape(n * k, d)
        _, self.mu, self.sd = _standardize_fit(flat)
        scale = 1.0 / np.sqrt(max(d, 1))
        self.sd = self.sd / scale
        Fn = (F - self.mu) / self.sd

        w = np.zeros(d, dtype=np.float64)
        vw = np.zeros_like(w)
        Y = np.eye(k, dtype=np.float64)[y.astype(np.int64)]
        for _ in range(self.steps):
            logits = np.einsum("nkd,d->nk", Fn, w)
            P = _softmax(logits)
            diff = (P - Y) / max(n, 1)
            gw = np.einsum("nk,nkd->d", diff, Fn) + self.reg * w
            vw = 0.8 * vw - self.lr * gw
            w += vw
        self.w = w
        return self

    def predict_proba(self, Q: np.ndarray, S: np.ndarray) -> np.ndarray:
        F = self._pair_features(Q.astype(np.float64), S.astype(np.float64))
        Fn = (F - self.mu) / self.sd
        logits = np.einsum("nkd,d->nk", Fn, self.w)
        return _softmax(logits)

    def predict(self, Q: np.ndarray, S: np.ndarray) -> np.ndarray:
        return self.predict_proba(Q, S).argmax(axis=-1)


def build_feature_matrix(
    records: Sequence[ImmutableFeatureRecord],
    arm: str,
    rng_seed: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (Q_matrix, S_matrix) for a given equal-prefix baseline or hidden-augmented arm."""
    lex = np.array([r.lexical_feat for r in records], dtype=np.float64)
    log = np.array([r.logit_feat for r in records], dtype=np.float64)
    emb = np.array([r.embed_feat for r in records], dtype=np.float64)
    pre = np.array([r.prefill_feat for r in records], dtype=np.float64)
    hid = np.array([r.live_hidden_feat for r in records], dtype=np.float64)
    spans = np.array([r.span_feats for r in records], dtype=np.float64)

    non_hidden = np.concatenate([lex, log, emb], axis=1)
    if arm == "prompt_only":
        Q = emb
    elif arm == "prefill_only":
        Q = pre
    elif arm == "lexical":
        Q = lex
    elif arm == "embeddings":
        Q = emb
    elif arm == "logit_traj":
        Q = log
    elif arm == "non_hidden_combined":
        Q = non_hidden
    elif arm == "prefill_plus_non_hidden":
        Q = np.concatenate([non_hidden, pre], axis=1)
    elif arm == "hidden_augmented":
        Q = np.concatenate([non_hidden, hid], axis=1)
    elif arm == "shuffled_states":
        rng = np.random.default_rng(rng_seed)
        # Within-family stratum shuffle of live hidden states
        hid_shuf = hid.copy()
        fams = [r.family for r in records]
        for fam in sorted(set(fams)):
            idx = [i for i, f in enumerate(fams) if f == fam]
            perm = rng.permutation(idx)
            hid_shuf[idx] = hid[perm]
        Q = np.concatenate([non_hidden, hid_shuf], axis=1)
    elif arm == "random_proj":
        rng = np.random.default_rng(rng_seed + 101)
        d = hid.shape[1]
        R = rng.normal(0.0, 1.0 / np.sqrt(max(d, 1)), size=(d, d))
        Q = np.concatenate([non_hidden, hid @ R], axis=1)
    else:
        raise ValueError(f"Unknown E1 arm: {arm}")
    return Q, spans


def evaluate_e1_surface(
    train_records: Sequence[ImmutableFeatureRecord],
    train_labels: Sequence[dict],
    dev_records: Sequence[ImmutableFeatureRecord],
    dev_labels: Sequence[dict],
    sites: Sequence[str],
    times: Sequence[int],
    primary_t: int = 8,
    seed: int = 17,
) -> dict[str, object]:
    """Run full E1 equal-prefix baseline ladder across all (site, t) and select one joint config on dev."""
    arms = (
        "prefill_only",
        "lexical",
        "logit_traj",
        "non_hidden_combined",
        "prefill_plus_non_hidden",
        "hidden_augmented",
        "shuffled_states",
        "shuffled_labels",
        "random_proj",
    )

    def checked_index(records, labels):
        by_site_time = {}
        seen = set()
        for r, y in zip(records, labels, strict=True):
            if r.row_id != y["row_id"]:
                raise ValueError("record/label alignment error")
            key = (r.row_id, r.site, r.t)
            if key in seen:
                raise ValueError("duplicate row/site/time")
            seen.add(key)
            by_site_time.setdefault((r.site, r.t), []).append((r, y))
        return by_site_time, {key[0] for key in seen}

    tr_by_st, train_ids = checked_index(train_records, train_labels)
    dv_by_st, dev_ids = checked_index(dev_records, dev_labels)
    if train_ids & dev_ids:
        raise ValueError("train/dev row IDs overlap")
    n_dev_assigned = len(dev_ids)
    surface: dict[str, dict[str, dict[str, dict]]] = {}

    for site in sites:
        surface[site] = {}
        for t in times:
            tr_pairs = tr_by_st.get((site, t), [])
            dv_pairs = dv_by_st.get((site, t), [])
            if not tr_pairs or not dv_pairs:
                continue

            # Deduplicate identical pre-evidence prefixes on train
            seen_tr = set()
            tr_dedup = []
            for r, y in tr_pairs:
                if r.prefix_digest not in seen_tr:
                    seen_tr.add(r.prefix_digest)
                    tr_dedup.append((r, y))

            tr_recs = [p[0] for p in tr_dedup]
            tr_ys = [p[1] for p in tr_dedup]
            dv_recs = [p[0] for p in dv_pairs]
            dv_ys = [p[1] for p in dv_pairs]

            y_bind_tr = np.array(
                [y["target_entity_idx"] for y in tr_ys], dtype=np.int64
            )
            y_rel_tr = np.array(
                [REL_CLASSES.index(y["derived_relation"]) for y in tr_ys],
                dtype=np.int64,
            )
            y_bind_dv = np.array(
                [y["target_entity_idx"] for y in dv_ys], dtype=np.int64
            )
            y_rel_dv = np.array(
                [REL_CLASSES.index(y["derived_relation"]) for y in dv_ys],
                dtype=np.int64,
            )

            elig_mask = np.array(
                [bool(y.get("pre_disclosure_eligible", True)) for y in dv_ys],
                dtype=bool,
            )
            base_err_mask = np.array(
                [not bool(y.get("base_correct", True)) for y in dv_ys], dtype=bool
            )
            base_same_bind = np.array(
                [y.get("model_choice_idx", -1) for y in dv_ys], dtype=np.int64
            )

            surface[site][str(t)] = {}
            for arm in arms:
                feat_arm = "hidden_augmented" if arm == "shuffled_labels" else arm
                Q_tr, S_tr = build_feature_matrix(tr_recs, feat_arm, rng_seed=seed)
                Q_dv, S_dv = build_feature_matrix(dv_recs, feat_arm, rng_seed=seed)

                yb_fit = y_bind_tr.copy()
                yr_fit = y_rel_tr.copy()
                if arm == "shuffled_labels":
                    rng = np.random.default_rng(seed + 77)
                    perm = rng.permutation(len(yb_fit))
                    yb_fit = yb_fit[perm]
                    yr_fit = yr_fit[perm]

                # Tune single shared L2 reg on train via simple holdout/internal CV? Use fixed balanced reg=1.0
                # per equal-capacity protocol or select on dev (reported transparently across full surface).
                best_joint = -1.0
                best_out = None
                for reg in L2_GRID:
                    p_bind = SharedCandidateScorer(reg=reg).fit(Q_tr, S_tr, yb_fit)
                    p_rel = LinearMulticlassProbe(
                        n_classes=len(REL_CLASSES), reg=reg
                    ).fit(Q_tr, yr_fit)
                    pred_b = p_bind.predict(Q_dv, S_dv)
                    pred_r = p_rel.predict(Q_dv)
                    joint_ok = (pred_b == y_bind_dv) & (pred_r == y_rel_dv)
                    elig_joint = (
                        float(joint_ok[elig_mask].mean()) if elig_mask.any() else 0.0
                    )
                    if elig_joint > best_joint:
                        best_joint = elig_joint
                        all_assigned_rate = float(joint_ok[elig_mask].sum()) / max(
                            n_dev_assigned, 1
                        )
                        err_elig = elig_mask & base_err_mask
                        on_base_err = (
                            float(joint_ok[err_elig].mean()) if err_elig.any() else None
                        )
                        same_mistake = (
                            float((pred_b[err_elig] == base_same_bind[err_elig]).mean())
                            if err_elig.any()
                            else None
                        )
                        best_out = {
                            "reg": reg,
                            "n_dev_reached": int(len(dv_ys)),
                            "n_dev_eligible": int(elig_mask.sum()),
                            "n_dev_assigned": int(n_dev_assigned),
                            "bind_acc_elig": round(
                                float(
                                    (pred_b[elig_mask] == y_bind_dv[elig_mask]).mean()
                                )
                                if elig_mask.any()
                                else 0.0,
                                4,
                            ),
                            "rel_acc_elig": round(
                                float((pred_r[elig_mask] == y_rel_dv[elig_mask]).mean())
                                if elig_mask.any()
                                else 0.0,
                                4,
                            ),
                            "joint_acc_elig": round(elig_joint, 4),
                            "early_correct_per_assigned": round(all_assigned_rate, 4),
                            "joint_acc_on_base_errors": None
                            if on_base_err is None
                            else round(on_base_err, 4),
                            "same_mistake_rate_on_base_errors": None
                            if same_mistake is None
                            else round(same_mistake, 4),
                        }
                surface[site][str(t)][arm] = best_out

    # Select ONE joint winning site at primary_t based on hidden_augmented joint_acc_elig
    best_site = None
    best_score = -1.0
    for site in sites:
        cell = surface.get(site, {}).get(str(primary_t), {}).get("hidden_augmented")
        if cell and cell["joint_acc_elig"] > best_score:
            best_score = cell["joint_acc_elig"]
            best_site = site

    return {
        "primary_t": primary_t,
        "selected_site": best_site,
        "n_dev_assigned": n_dev_assigned,
        "surface": surface,
    }
