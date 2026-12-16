"""Fused diagonal linear recurrence x_t = a_t ⊙ x_{t-1} + b_t as one Triton kernel.

The picard inner clock re-solves this recurrence once per descent sweep. The log-space
scan needs ~10 elementwise passes plus two logcumsumexp; this kernel reads a, b once and
writes x once (and the backward is one reverse pass), so a sweep's scan becomes purely
memory-bound. Linear space is stable here because 0 < a_t < 1: products only shrink.

Layout [B, T, D] contiguous; one program per (batch, block of D channels) walks t.
"""

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _scan_fwd(A, Bv, X0, Out, T, D, BLOCK: tl.constexpr):
        pb = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < D
        h = tl.load(X0 + pb * D + offs, mask=m, other=0.0).to(tl.float32)
        base = pb * T * D
        for t in range(T):
            p = base + t * D + offs
            a = tl.load(A + p, mask=m, other=0.0).to(tl.float32)
            b = tl.load(Bv + p, mask=m, other=0.0).to(tl.float32)
            h = a * h + b
            tl.store(Out + p, h, mask=m)

    @triton.jit
    def _scan_bwd(A, X, X0, G, GA, GB, GX0, T, D, BLOCK: tl.constexpr):
        pb = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < D
        base = pb * T * D
        carry = tl.zeros([BLOCK], dtype=tl.float32)      # a_{t+1} · ∂L/∂b_{t+1}
        for i in range(T):
            t = T - 1 - i
            p = base + t * D + offs
            gb = tl.load(G + p, mask=m, other=0.0).to(tl.float32) + carry
            if t > 0:
                xp = tl.load(X + p - D, mask=m, other=0.0)
            else:
                xp = tl.load(X0 + pb * D + offs, mask=m, other=0.0)
            tl.store(GB + p, gb, mask=m)
            tl.store(GA + p, gb * xp, mask=m)
            carry = tl.load(A + p, mask=m, other=0.0).to(tl.float32) * gb
        tl.store(GX0 + pb * D + offs, carry, mask=m)


def _grid(Bsz, D, block):
    return (Bsz, triton.cdiv(D, block))


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, x0):
        a, b, x0 = a.contiguous().float(), b.contiguous().float(), x0.contiguous().float()
        Bsz, T, D = b.shape
        out = torch.empty_like(b)
        blk = 128 if D >= 128 else triton.next_power_of_2(D)
        _scan_fwd[_grid(Bsz, D, blk)](a, b, x0, out, T, D, BLOCK=blk)
        ctx.save_for_backward(a, out, x0)
        ctx.blk = blk
        return out

    @staticmethod
    def backward(ctx, g):
        a, out, x0 = ctx.saved_tensors
        Bsz, T, D = out.shape
        g = g.contiguous().float()
        ga, gb, gx0 = torch.empty_like(a), torch.empty_like(a), torch.empty_like(x0)
        _scan_bwd[_grid(Bsz, D, ctx.blk)](a, out, x0, g, ga, gb, gx0, T, D, BLOCK=ctx.blk)
        return ga, gb, gx0


def triton_scan(a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """x_t = a_t x_{t-1} + b_t, x_{-1} = x0. a, b: [B,T,D] with 0 < a ≤ 1; x0: [B,D]."""
    return _Scan.apply(a, b, x0)
