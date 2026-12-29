"""R1: predict an operation and two candidate pointers from prefill states."""

import math

import torch
from torch import nn
from torch.nn import functional as F

R1_INTENTS = ("lookup", "NONE", "CLARIFY", "reach")


class EqualCapReader(nn.Module):
    """Equal-capacity span-pointer + attended op readout head."""

    def __init__(
        self,
        d_q: int = 2048,
        d_c: int = 2048,
        d_proj: int = 128,
        n_intents: int = 4,
        use_cand: bool = True,
    ):
        super().__init__()
        self.use_cand = use_cand
        self.q_proj = nn.Sequential(
            nn.LayerNorm(d_q), nn.Linear(d_q, d_proj), nn.GELU(), nn.LayerNorm(d_proj)
        )
        if use_cand:
            self.c_proj = nn.Sequential(
                nn.LayerNorm(d_c),
                nn.Linear(d_c, d_proj),
                nn.GELU(),
                nn.LayerNorm(d_proj),
            )
            self.arg1_q = nn.Linear(d_proj, d_proj)
            self.arg2_q = nn.Linear(d_proj, d_proj)
            self.no_arg1 = nn.Parameter(torch.zeros(1, d_proj))
            self.no_arg2 = nn.Parameter(torch.zeros(1, d_proj))
            self.op_head = nn.Linear(d_proj * 2, n_intents)
        else:
            self.op_head = nn.Linear(d_proj, n_intents)
            self.a1_qonly = nn.Linear(d_proj, 5)
            self.a2_qonly = nn.Linear(d_proj, 5)
        self.scale = 1.0 / math.sqrt(d_proj)

    def forward(self, h_q: torch.Tensor, h_cand: torch.Tensor):
        q = self.q_proj(h_q)
        if not self.use_cand:
            return self.op_head(q), self.a1_qonly(q), self.a2_qonly(q)
        c = self.c_proj(h_cand)
        B = q.size(0)
        c1 = torch.cat([c, self.no_arg1.expand(B, 1, -1)], dim=1)
        c2 = torch.cat([c, self.no_arg2.expand(B, 1, -1)], dim=1)
        a1 = torch.bmm(c1, self.arg1_q(q).unsqueeze(-1)).squeeze(-1) * self.scale
        a2 = torch.bmm(c2, self.arg2_q(q).unsqueeze(-1)).squeeze(-1) * self.scale
        w1 = F.softmax(a1[:, :4], dim=-1).unsqueeze(1)
        c_focus = torch.bmm(w1, c).squeeze(1)
        op = self.op_head(torch.cat([q, c_focus], dim=-1))
        return op, a1, a2


class Reader(EqualCapReader):
    """The released head, with the original training-set centering buffers."""

    def __init__(self):
        super().__init__()
        self.register_buffer("q_mean", torch.zeros(1, 2048))
        self.register_buffer("c_mean", torch.zeros(1, 1, 2048))

    def forward(self, q, c):
        if q.ndim == 1 and c.ndim == 2:
            q, c = q.unsqueeze(0), c.unsqueeze(0)
        if q.ndim != 2 or q.shape[1] != 2048 or c.shape != (q.shape[0], 4, 2048):
            raise ValueError(
                "expected [batch,2048] query and [batch,4,2048] candidates"
            )
        return super().forward(
            q.to(self.q_mean) - self.q_mean, c.to(self.c_mean) - self.c_mean
        )
