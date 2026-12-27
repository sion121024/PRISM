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
import torch.utils.checkpoint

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
            if self.training and torch.is_grad_enabled():
                # the parallel scan keeps log2(T) [B,T,D,N] tensors per block: recompute them in backward
                h = torch.utils.checkpoint.checkpoint(lambda t, b=b: b(t)[0], h, use_reentrant=False)
            else:
                h, _ = b(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return self._state


try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
    _HAVE_FLA = True
except Exception:
    _HAVE_FLA = False


class GatedDeltaLayer(nn.Module):
    def __init__(self, d_model, heads=4, d_head=32, mlp_mult: float = 0.0):
        super().__init__()
        # optional SwiGLU block after the mixer (the standard Gated DeltaNet block layout)
        self.mlp = None
        if mlp_mult > 0:
            hid = int(mlp_mult * d_model)
            self.mlp = nn.ModuleDict(dict(norm=nn.LayerNorm(d_model), w12=nn.Linear(d_model, 2 * hid, bias=False),
                                          w3=nn.Linear(hid, d_model, bias=False)))
            nn.init.normal_(self.mlp.w3.weight, std=0.02 / math.sqrt(2))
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
        if h.is_cuda and _HAVE_FLA:     # same recurrence through fla's fused chunk kernel (read after write)
            with torch.autocast("cuda", enabled=False):
                o, _ = _fla_gdr(q.float(), k.float(), v.float(), torch.log(keep.float().clamp_min(1e-30)),
                                beta.float(), scale=1.0)
            o = o.to(h.dtype).reshape(B, T, -1)
        else:
            S = h.new_zeros(B, self.H, self.dh, self.dh)
            outs = []
            for t in range(T):
                S = keep[:, t, :, None, None] * S
                err = v[:, t] - torch.einsum("bhvk,bhk->bhv", S, k[:, t])
                S = S + (beta[:, t, :, None] * err).unsqueeze(-1) * k[:, t].unsqueeze(-2)
                outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]))
            o = torch.stack(outs, 1).reshape(B, T, -1)
        o = F.rms_norm(o, (o.shape[-1],)) * F.silu(self.gate(hn))
        h = h + self.out(o)
        if self.mlp is not None:
            a, b = self.mlp.w12(self.mlp.norm(h)).chunk(2, -1)
            h = h + self.mlp.w3(F.silu(a) * b)
        return h


class GatedDeltaLM(_LMBase):
    def __init__(self, vocab_size, d_model=128, n_layers=2, heads=4, d_head=32, mlp_mult: float = 0.0):
        super().__init__(vocab_size, d_model)
        self.layers = nn.ModuleList([GatedDeltaLayer(d_model, heads, d_head, mlp_mult)
                                     for _ in range(n_layers)])
        self._state = n_layers * heads * d_head * d_head

    def forward(self, tokens, **_):
        h = self.embed(tokens)
        for l in self.layers:
            h = l(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return self._state


# ---------------------------------------------------------------------- #
# Transformer (GPT-style, pre-norm, RoPE, SwiGLU, causal SDPA)            #
# ---------------------------------------------------------------------- #

def _rope(x, base=10000.0):
    """x: [B, H, T, D] → rotary-embedded x (no learned positions → can extrapolate)."""
    B, H, T, D = x.shape
    half = D // 2
    freq = base ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
    ang = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * freq[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, heads, mlp_mult=8 / 3, window: int = 0):
        super().__init__()
        self.h, self.window = heads, window
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.n2 = nn.LayerNorm(d_model)
        hid = int(mlp_mult * d_model)
        self.w12 = nn.Linear(d_model, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, d_model, bias=False)
        nn.init.normal_(self.o.weight, std=0.02 / math.sqrt(2))
        nn.init.normal_(self.w3.weight, std=0.02 / math.sqrt(2))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = _rope(q), _rope(k)
        if self.window:     # sliding-window control: each token sees only the last `window`
            i = torch.arange(T, device=x.device)
            m = (i[:, None] >= i[None]) & (i[:, None] - i[None] < self.window)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        a, b = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(a) * b)


class TransformerLM(_LMBase):
    """KV cache grows with context: state_floats reported per token of context."""

    def __init__(self, vocab_size, d_model=128, n_layers=2, heads=4, window: int = 0):
        super().__init__(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, heads, window=window)
                                     for _ in range(n_layers)])
        self._state = 2 * n_layers * d_model     # per context token

    def forward(self, tokens, **_):
        h = self.embed(tokens)
        for b in self.blocks:
            h = b(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return f"{self._state}/token"
