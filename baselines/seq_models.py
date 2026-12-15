"""
Baselines with the same interface as PRISMU: forward(tokens) -> {'logits', ...}.

* MambaLM        — stacked selective-SSM blocks (baselines.mamba_lm.MambaBlock).
* GatedDeltaLM   — Gated DeltaNet-style fast-weight memory read *directly*
                   (o = S q). Same fixed-size matrix memory and the same delta
                   write as PRISM-U, but no energy and no inner clock. This is
                   the control that tells whether the energy/descent adds
                   anything beyond a learned delta-rule memory.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_lm import MambaBlock


class _LMBase(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.norm_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight

    def num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MambaLM(_LMBase):
    def __init__(self, vocab_size, d_model=128, n_layers=2, d_state=16, expand=2):
        super().__init__(vocab_size, d_model)
        self.blocks = nn.ModuleList([MambaBlock(d_model, d_state=d_state, expand=expand)
                                     for _ in range(n_layers)])
        for b in self.blocks:
            nn.init.constant_(b.dt_proj.bias, math.log(math.expm1(1.0)))
        self._state = n_layers * d_model * expand * d_state

    def forward(self, tokens, **_):
        h = self.embed(tokens)
        for b in self.blocks:
            h, _ = b(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return self._state


class GatedDeltaLayer(nn.Module):
    def __init__(self, d_model, heads=4, d_head=32):
        super().__init__()
        self.H, self.dh = heads, d_head
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * heads * d_head, bias=False)
        self.conv = nn.Conv1d(3 * heads * d_head, 3 * heads * d_head, 4, padding=3,
                              groups=3 * heads * d_head)
        self.beta = nn.Linear(d_model, heads)
        self.keep = nn.Linear(d_model, heads)
        nn.init.constant_(self.keep.bias, 4.0)
        self.gate = nn.Linear(d_model, heads * d_head)
        self.out = nn.Linear(heads * d_head, d_model, bias=False)
        nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2))

    def forward(self, h):
        B, T, _ = h.shape
        hn = self.norm(h)
        qkv = self.conv(self.qkv(hn).transpose(1, 2))[:, :, :T].transpose(1, 2)
        q, k, v = F.silu(qkv).view(B, T, 3, self.H, self.dh).unbind(2)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.beta(hn))
        keep = torch.sigmoid(self.keep(hn))
        S = h.new_zeros(B, self.H, self.dh, self.dh)
        outs = []
        for t in range(T):
            S = keep[:, t, :, None, None] * S
            err = v[:, t] - torch.einsum("bhvk,bhk->bhv", S, k[:, t])
            S = S + (beta[:, t, :, None] * err).unsqueeze(-1) * k[:, t].unsqueeze(-2)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]))
        o = torch.stack(outs, 1).reshape(B, T, -1)
        o = F.rms_norm(o, (o.shape[-1],)) * F.silu(self.gate(hn))
        return h + self.out(o)


class GatedDeltaLM(_LMBase):
    def __init__(self, vocab_size, d_model=128, n_layers=2, heads=4, d_head=32):
        super().__init__(vocab_size, d_model)
        self.layers = nn.ModuleList([GatedDeltaLayer(d_model, heads, d_head)
                                     for _ in range(n_layers)])
        self._state = n_layers * heads * d_head * d_head

    def forward(self, tokens, **_):
        h = self.embed(tokens)
        for l in self.layers:
            h = l(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return self._state
