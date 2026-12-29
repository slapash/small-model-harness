"""E3R: temporary learned K/V side memory, not a native cache extension."""

import math
import sys
import types
from contextlib import contextmanager

import torch
from torch import nn


class Writer(nn.Module):
    """GRU encoder over the identity token embeddings -> per-layer KV slots.

    Initialisation per E3R: small random projections (not zero) and bounded nonzero gain.
    """

    def __init__(self, d_in, d_mid, n_layers, n_kv_heads, slots, hd, gain_init=0.1):
        super().__init__()
        self.gru = nn.GRU(d_in, 128, batch_first=True)
        self.trunk = nn.Sequential(
            nn.Linear(128, 512), nn.GELU(), nn.Linear(512, d_mid), nn.LayerNorm(d_mid)
        )
        self.heads = nn.ModuleList(
            [nn.Linear(d_mid, 2 * n_kv_heads * slots * hd) for _ in range(n_layers)]
        )
        for h in self.heads:
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)
        # bounded gain in (0,1), small nonzero init (plan: "small nonzero bounded initial gain")
        self.gain_init = float(gain_init)
        self.raw_gain = nn.Parameter(
            torch.full((n_layers,), math.log(gain_init / (1.0 - gain_init)))
        )
        self.n_kv_heads, self.slots, self.hd = n_kv_heads, slots, hd

    def gains(self):
        return torch.sigmoid(self.raw_gain)

    def forward(self, ids, emb_matrix):
        x = (
            emb_matrix[torch.as_tensor(ids, device=emb_matrix.device, dtype=torch.long)]
            .float()
            .unsqueeze(0)
        )
        _, h = self.gru(x)
        u = self.trunk(h[-1])
        outs = []
        for hd_ in self.heads:
            o = hd_(u).view(2, 1, self.n_kv_heads, self.slots, self.hd)
            outs.append({"k": o[0], "v": o[1]})
        return outs


def _make_forward(orig_forward, mod, ent):
    def forward(
        self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs
    ):
        valid = ent.get("valid")
        if valid is not None and not bool(valid.any()):
            return orig_forward(
                hidden_states, position_embeddings, attention_mask, cache, **kwargs
            )
        if hidden_states.shape[0] != 1:
            raise ValueError("use one sequence per bank")

        # Model-level padding masks are expanded by Transformers before this hook.
        # Require the same per-query mask for native and augmented attention.
        if attention_mask is not None and (
            attention_mask.ndim != 4
            or attention_mask.shape[:3] != (1, 1, hidden_states.shape[1])
            or not (
                attention_mask.dtype == torch.bool or attention_mask.is_floating_point()
            )
        ):
            raise ValueError(
                "expected a 4D boolean or additive mask [1,1,queries,keys] at the attention layer"
            )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mod.apply_rotary_pos_emb(q, k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)

        iface = mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mod.eager_attention_forward
        )
        a, _ = iface(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        B, Hq, T, D = q.shape
        Hkv = k.shape[1]
        groups = Hq // Hkv
        S_nat = k.shape[2]
        mk = ent["k"].to(torch.float32)
        mv = ent["v"].to(torch.float32)
        slots = mk.shape[2]
        if mk.shape[0] == 1 and B > 1:
            mk = mk.expand(B, -1, -1, -1)
            mv = mv.expand(B, -1, -1, -1)
        Kaug = torch.cat([k.float(), mk], dim=2)
        Vaug = torch.cat([v.float(), mv], dim=2)

        # Combined additive mask [B,1,T,S_nat+slots]: native entries 0/-inf, memory slots 0/-inf.
        # NOTE: transformers>=5 passes a BOOLEAN sdpa mask (True = attend) for cached multi-token
        # continuations; treating it as additive leaks the future (all entries finite). Convert explicitly.
        row = torch.arange(T, device=q.device).unsqueeze(1)
        col = torch.arange(S_nat, device=q.device).unsqueeze(0)
        causal = col <= (S_nat - T + row)  # [T,S_nat] bool
        base = torch.zeros(B, 1, T, S_nat, device=q.device, dtype=torch.float32)
        if attention_mask is not None:
            am = attention_mask[..., :S_nat]
            if am.shape[-1] != S_nat:
                raise ValueError("mask is shorter than the native keys")
            if am.dtype == torch.bool:
                base = base.masked_fill(~am, float("-inf"))
            else:
                base = am.float()
        mb = torch.zeros(B, 1, T, slots, device=q.device, dtype=torch.float32)
        if valid is not None:
            mb = mb.masked_fill(~valid.view(1, 1, 1, slots), float("-inf"))
        base = base.masked_fill(~causal.view(1, 1, T, S_nat), float("-inf"))
        mask = torch.cat([base, mb], dim=-1)

        Kr = Kaug.repeat_interleave(groups, dim=1)
        Vr = Vaug.repeat_interleave(groups, dim=1)
        sc = torch.matmul(q.float(), Kr.transpose(-1, -2)) * self.scaling
        sc = sc + mask
        p = torch.softmax(sc, dim=-1, dtype=torch.float32)
        b = torch.matmul(p, Vr).transpose(1, 2)  # [B,T,H,D] float32

        gain = ent["gain"]
        out = (a.float() + gain * (b - a.float())).to(a.dtype)
        gate = torch.sigmoid(self.g_proj(hidden_states)).unsqueeze(-1)
        out = (out * gate).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out), None

    return forward


@contextmanager
def memory_bank(model, outs, gains, layers=(2, 6, 10, 14, 18, 22), valid=None):
    """Temporarily expose four side slots per full-attention layer. Use exclusively."""
    if model.training or model.config._attn_implementation != "eager":
        raise ValueError("use eval() and eager attention")
    if (
        not layers
        or len(set(layers)) != len(layers)
        or len(outs) != len(layers)
        or len(gains) != len(layers)
    ):
        raise ValueError("supply one bank and gain per unique layer")
    if valid is not None and (valid.dtype != torch.bool or valid.shape != (4,)):
        raise ValueError("valid must be a boolean four-slot mask")
    previous = []
    try:
        for index, pair, gain in zip(layers, outs, gains, strict=True):
            if (
                not 0 <= index < len(model.model.layers)
                or model.config.layer_types[index] != "full_attention"
            ):
                raise ValueError(f"expected full attention at layer {index}")
            attn = model.model.layers[index].self_attn
            if getattr(attn, "g_proj", None) is None or attn.sliding_window is not None:
                raise ValueError("expected gated full attention")
            dev = attn.q_proj.weight.device
            shape = (1, model.config.num_key_value_heads, 4, attn.head_dim)
            if any(pair[k].shape != shape or pair[k].device != dev for k in ("k", "v")):
                raise ValueError(f"expected K and V of shape {shape} on {dev}")
            if not torch.is_tensor(gain) or gain.numel() != 1:
                raise ValueError("expected one scalar tensor gain per layer")
            mod = sys.modules[type(attn).__module__]
            ent = {
                **pair,
                "gain": gain.to(dev),
                "valid": None if valid is None else valid.to(dev),
            }
            previous.append((attn, vars(attn).get("forward")))
            attn.forward = types.MethodType(_make_forward(attn.forward, mod, ent), attn)
        yield
    finally:
        for attn, old in reversed(previous):
            if old is None:
                del attn.forward
            else:
                attn.forward = old
