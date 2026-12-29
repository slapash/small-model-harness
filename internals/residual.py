"""E3 receipt-only residual writer and distillation."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

E3_INJECT_LAYER = 10


class Rank16FactEncoder(nn.Module):
    """Encodes a factual receipt's frozen token embeddings into a single bounded residual delta."""

    def __init__(self, hidden_size: int = 2048, rank: int = 16, max_norm: float = 12.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.max_norm = max_norm
        # Content-based pooling over receipt token embeddings -> rank-16 bottleneck -> hidden_size
        self.in_norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, rank, bias=True)
        self.act = nn.GELU()
        self.attn_score = nn.Linear(rank, 1, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        # Small init so initial delta is near zero
        nn.init.normal_(self.up.weight, std=0.01)

    def forward(self, receipt_embeds: torch.Tensor) -> torch.Tensor:
        """receipt_embeds: (T_rec, D) or (B, T_rec, D) frozen embeddings -> (D,) or (B, D) bounded delta."""
        squeeze = receipt_embeds.ndim == 2
        if squeeze:
            receipt_embeds = receipt_embeds.unsqueeze(0)
        h = self.act(self.down(self.in_norm(receipt_embeds.float())))  # (B, T, rank)
        w = torch.softmax(self.attn_score(h), dim=1)  # (B, T, 1)
        pooled = (w * h).sum(dim=1)  # (B, rank)
        delta = self.up(pooled)  # (B, D)
        # Hard norm bound so delta stays within max_norm
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(self.max_norm / norm, max=1.0)
        delta = delta * scale
        return delta.squeeze(0) if squeeze else delta


def distill_kl_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """KL(teacher || student) over a short shared suffix after the carrier token."""
    t_prob = F.softmax(teacher_logits.float() / temperature, dim=-1)
    s_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_logp = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    return (t_prob * (t_logp - s_logp)).sum(dim=-1).mean() * (temperature**2)


def make_single_pos_residual_hook(delta_1d: torch.Tensor, target_pos: int):
    """Add `delta_1d` ONLY at sequence index `target_pos` at the hooked block output."""

    def _hook(module, args, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        h_new = h.clone()
        pos = target_pos
        h_new[:, pos, :] = h_new[:, pos, :] + delta_1d.to(
            dtype=h_new.dtype, device=h_new.device
        )
        return (h_new,) + out[1:] if is_tup else h_new

    return _hook


@torch.no_grad()
def generate_e3_forked(
    model: torch.nn.Module,
    prefix_ids: Sequence[int],
    carrier_id: int,
    eos_token_ids: Sequence[int],
    decode_token_fn,
    max_new_tokens: int = 16384,
    mode: str = "carrier_only",  # carrier_only | compact_text | internal_delta
    compact_text_ids: Sequence[int] | None = None,
    delta_vec: torch.Tensor | None = None,
    inject_layer: int = E3_INJECT_LAYER,
) -> tuple[tuple[int, ...], str, str]:
    """Fork from an exact t=8 prefix in isolation (rebuilding cache cleanly), inject once, continue freely."""
    device = next(model.parameters()).device
    eos_set = set(int(x) for x in eos_token_ids)

    if mode not in ("carrier_only", "internal_delta", "compact_text"):
        raise ValueError("unknown mode")
    if mode == "compact_text":
        if compact_text_ids is None:
            raise ValueError("missing text tokens")
        full_prefix = list(prefix_ids) + list(compact_text_ids) + [carrier_id]
    else:
        full_prefix = list(prefix_ids) + [carrier_id]

    x = torch.tensor([full_prefix], device=device, dtype=torch.long)

    if mode == "internal_delta":
        if delta_vec is None:
            raise ValueError("missing delta")
        with residual_at(model, delta_vec, len(full_prefix) - 1, inject_layer):
            out = model(input_ids=x, use_cache=True)
    else:
        out = model(input_ids=x, use_cache=True)
    # The hook is removed before the first continuation step.
    past = out.cache
    logits = out.logits[0, -1]
    gen_ids: list[int] = []
    gen_texts: list[str] = []
    finish_reason = "length"
    for _ in range(max_new_tokens):
        nxt_id = int(logits.argmax(dim=-1).item())
        gen_ids.append(nxt_id)
        gen_texts.append(decode_token_fn(nxt_id))
        if nxt_id in eos_set:
            finish_reason = "stop"
            break
        out = model(
            input_ids=torch.tensor([[nxt_id]], device=device, dtype=torch.long),
            cache=past,
            use_cache=True,
        )
        past = out.cache
        logits = out.logits[0, -1]

    clean_texts = (
        gen_texts[:-1] if (finish_reason == "stop" and gen_texts) else gen_texts
    )
    return tuple(gen_ids), "".join(clean_texts), finish_reason


@contextmanager
def residual_at(model, delta, pos, layer=10):
    """Patch one position of a full forward pass; remove the hook even on failure."""
    if (
        not 0 <= layer < len(model.model.layers)
        or pos < 0
        or delta.shape != (model.config.hidden_size,)
    ):
        raise ValueError("invalid layer, position or residual width")
    handle = model.model.layers[layer].register_forward_hook(
        make_single_pos_residual_hook(delta, pos)
    )
    try:
        yield
    finally:
        handle.remove()


def distillation_step(model, encoder, optimizer, prefix, receipt, carrier, suffix):
    """One E3 step on token IDs. Teacher sees the receipt; student receives its delta."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze the backbone and use eval() first")
    if not len(receipt) or not len(suffix):
        raise ValueError("receipt and teacher continuation must not be empty")
    prefix, receipt, suffix = map(list, (prefix, receipt, suffix))
    embedding = model.get_input_embeddings()

    def ids(values):
        return torch.tensor(values, device=embedding.weight.device, dtype=torch.long)

    def logits(tokens):
        result = model(
            input_ids=ids([tokens + [carrier] + suffix[:-1]]), use_cache=False
        )
        return result.logits[0, -len(suffix) :, :].float()

    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        teacher = logits(prefix + receipt)
        features = embedding(ids(receipt)).detach()
    delta = encoder(features)
    with residual_at(model, delta, len(prefix)):
        student = logits(prefix)
    loss = distill_kl_loss(student, teacher)
    loss.backward()
    optimizer.step()
    return loss.item()
