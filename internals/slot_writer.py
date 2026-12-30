"""Open-vocabulary causal native-slot writer: channel-wise affine skip + width-96 MLP.

Maps frozen input token embeddings (1 or 2 pieces) to post-block-2 residual states
without running the language model in ``forward()``.
"""

import torch
from torch import nn
import torch.nn.functional as F


def expand_slot(seq, pos, piece_ids):
    """Replace a single neutral slot token at ``pos`` with ``piece_ids``."""
    return seq[:pos] + list(piece_ids) + seq[pos + 1 :]


def insert_span(hidden, start_pos, values):
    """Replace a contiguous span ``[start_pos, start_pos + span)`` per batch row."""
    if (
        values.ndim != 3
        or values.shape[0] != len(hidden)
        or values.shape[2] != hidden.shape[2]
        or len(start_pos) != len(hidden)
        or values.dtype != hidden.dtype
        or start_pos.min() < 0
        or start_pos.max() + values.shape[1] > hidden.shape[1]
    ):
        raise ValueError("span shape, dtype, or bounds mismatch")
    out = hidden.clone()
    rows = torch.arange(len(hidden), device=hidden.device)[:, None]
    cols = start_pos[:, None] + torch.arange(values.shape[1], device=hidden.device)
    out[rows, cols] = values
    return out


def nearest_l2(queries, refs):
    """Exact nearest Euclidean reference index and L2^2 gap to runner-up."""
    q = queries.float()
    r = refs.float()
    scores = 2 * q @ r.T - r.square().sum(1)
    top, idx = scores.topk(2, dim=1)
    return idx[:, 0], top[:, 0] - top[:, 1]


def vocab_cosine(queries, embedding_weight):
    """Nearest vocabulary token ID by cosine similarity and top-2 margin."""
    scores = F.normalize(queries.float()) @ F.normalize(embedding_weight.float()).T
    top, idx = scores.topk(2, dim=1)
    return idx[:, 0], top[:, 0] - top[:, 1]


class NativeSlotWriter(nn.Module):
    """Causal 2-position writer (589,920 trainable params at d=2048, width=96)."""

    def __init__(self, hidden_size=2048, width=96):
        super().__init__()
        self.d = hidden_size
        self.width = width
        for name in ("mu", "prev", "target", "gain", "lag"):
            self.register_buffer(name, torch.zeros(2, hidden_size))
        for name in ("s", "scale"):
            self.register_buffer(name, torch.ones(2, 1))
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_size, width),
            nn.SiLU(),
            nn.Linear(width, hidden_size, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    @torch.no_grad()
    def calibrate(self, x, y):
        """Fit closed-form per-channel ridge-stabilized affine skip on ``(x, y)``."""
        for j in (0, 1):
            valid = x[:, j].abs().sum(-1) > 0
            a = x[valid, j]
            b = x[valid, 0] * j
            t = y[valid, j]
            self.mu[j] = a.mean(0)
            self.prev[j] = b.mean(0)
            self.target[j] = t.mean(0)
            a = a - self.mu[j]
            b = b - self.prev[j]
            t = t - self.target[j]
            self.s[j] = a.square().mean().sqrt()
            self.scale[j] = t.square().mean().sqrt()
            ridge = 1e-4 * self.s[j] ** 2
            aa = (a * a).mean(0) + ridge
            ab = (a * b).mean(0)
            bb = (b * b).mean(0) + ridge
            den = aa * bb - ab.square()
            self.gain[j] = (bb * (a * t).mean(0) - ab * (b * t).mean(0)) / den
            self.lag[j] = (aa * (b * t).mean(0) - ab * (a * t).mean(0)) / den

    def forward(self, x, affine=False):
        a = x.float() - self.mu
        b = torch.stack((torch.zeros_like(x[:, 0]), x[:, 0]), dim=1) - self.prev
        y = self.target + a * self.gain + b * self.lag
        if affine:
            return y
        return y + self.scale * self.net(torch.cat((a, b), dim=-1) / self.s)


def fit_slot_writer(writer, x_train, y_train, x_val, y_val, epochs=20, batch_size=256, lr=1e-3):
    """Calibrate affine skip, train MLP correction, and restore best validation epoch."""
    writer.calibrate(x_train, y_train)
    opt = torch.optim.AdamW(writer.parameters(), lr=lr, weight_decay=0.01)
    trace = []
    best_val = float("inf")
    best_state = None

    def masked_mse(inp, target):
        err = ((writer(inp) - target) / writer.scale).square().mean(-1)
        mask = inp.abs().sum(-1) > 0
        return (err * mask).sum() / mask.sum()

    for epoch in range(epochs + 1):
        norms = []
        if epoch:
            for idx in torch.randperm(len(x_train), device=x_train.device).split(batch_size):
                loss = masked_mse(x_train[idx], y_train[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norms.append(nn.utils.clip_grad_norm_(writer.parameters(), 1.0))
                opt.step()
        with torch.no_grad():
            tr_loss = masked_mse(x_train, y_train).item()
            va_loss = masked_mse(x_val, y_val).item()
            if not (0.0 <= tr_loss < float("inf") and 0.0 <= va_loss < float("inf")):
                raise ValueError("nonfinite writer loss")
            trace.append(
                {
                    "epoch": epoch,
                    "train": tr_loss,
                    "val": va_loss,
                    "grad_norm": torch.stack(norms).mean().item() if norms else None,
                }
            )
            if va_loss < best_val:
                best_val = va_loss
                best_state = {k: v.clone() for k, v in writer.state_dict().items()}

    writer.load_state_dict(best_state)
    return trace
