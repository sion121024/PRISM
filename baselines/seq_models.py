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


# ---------------------------------------------------------------------- #
# Mamba-2 (SSD) — scalar-decay selective SSM, fused through fla on GPU    #
# ---------------------------------------------------------------------- #

try:
    from fla.ops.simple_gla import chunk_simple_gla as _fla_sgla
    _HAVE_SGLA = True
except Exception:
    _HAVE_SGLA = False


def ssd_reference(C, Bm, V, g):
    """Mamba-2 SSD in its exact quadratic (masked) form. C,Bm [B,T,H,N], V [B,T,H,P], g [B,T,H] = dt·A ≤ 0.
    y_t = Σ_{s≤t} exp(Σ_{s<r≤t} g_r) (C_t·B_s) v_s  ==  h_t = exp(g_t) h_{t-1} + v_t B_tᵀ,  y_t = h_t C_t."""
    G = g.float().cumsum(1).transpose(1, 2)                                  # [B,H,T]
    diff = G.unsqueeze(-1) - G.unsqueeze(-2)                                 # G_t − G_s
    T = g.shape[1]
    mask = torch.ones(T, T, dtype=torch.bool, device=g.device).tril()
    L = torch.where(mask, diff, torch.full_like(diff, -float("inf"))).exp()
    S = torch.einsum("bthn,bshn->bhts", C.float(), Bm.float()) * L
    return torch.einsum("bhts,bshp->bthp", S, V.float())


class Mamba2Layer(nn.Module):
    """Mamba-2 block (Dao & Gu 2024): in_proj → (z, x, B, C, dt), causal depthwise conv on (x,B,C), SSD with
    per-head scalar decay A, skip D, gated RMSNorm, out_proj. ngroups=1 (B, C shared across heads)."""

    def __init__(self, d_model, d_state=64, headdim=64, expand=2, d_conv=4):
        super().__init__()
        self.di, self.N, self.P = expand * d_model, d_state, headdim
        assert self.di % headdim == 0, f"Mamba-2: expand*d_model={self.di} must be divisible by headdim={headdim}"
        self.H = self.di // headdim
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.di + 2 * d_state + self.H, bias=False)
        cdim = self.di + 2 * d_state
        self.conv = nn.Conv1d(cdim, cdim, d_conv, padding=d_conv - 1, groups=cdim)
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))        # softplus⁻¹(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.H).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.H))
        self.out_proj = nn.Linear(self.di, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2))

    def forward(self, h):
        Bsz, T, _ = h.shape
        z, xbc, dt = self.in_proj(self.norm(h)).split([self.di, self.di + 2 * self.N, self.H], -1)
        xbc = F.silu(self.conv(xbc.transpose(1, 2))[:, :, :T].transpose(1, 2))
        x, Bm, C = xbc.split([self.di, self.N, self.N], -1)
        dt = F.softplus(dt.float() + self.dt_bias)                             # [B,T,H]
        g = -torch.exp(self.A_log.float()) * dt                                 # log decay ≤ 0
        x = x.view(Bsz, T, self.H, self.P)
        V = x.float() * dt.unsqueeze(-1)
        Bh = Bm.float().unsqueeze(2).expand(Bsz, T, self.H, self.N)
        Ch = C.float().unsqueeze(2).expand(Bsz, T, self.H, self.N)
        if h.is_cuda and _HAVE_SGLA:
            with torch.autocast("cuda", enabled=False):
                y, _ = _fla_sgla(Ch.contiguous(), Bh.contiguous(), V.contiguous(), g.contiguous(), scale=1.0)
        else:
            y = ssd_reference(Ch, Bh, V, g)
        y = y + self.D.view(1, 1, -1, 1) * x.float()
        y = y.reshape(Bsz, T, self.di).to(h.dtype)
        y = F.rms_norm(y * F.silu(z), (self.di,))
        return h + self.out_proj(y)


class Mamba2LM(_LMBase):
    def __init__(self, vocab_size, d_model=256, n_layers=4, d_state=64, headdim=64, expand=2):
        super().__init__(vocab_size, d_model)
        self.layers = nn.ModuleList([Mamba2Layer(d_model, d_state, headdim, expand) for _ in range(n_layers)])
        self._state = n_layers * (expand * d_model) * d_state

    def forward(self, tokens, **_):
        h = self.embed(tokens)
        for l in self.layers:
            h = l(h)
        return {"logits": self.head(self.norm_f(h))}

    def state_floats(self):
        return self._state
