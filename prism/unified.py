"""
PRISM-U — Unified-energy PRISM (2026-12 revival).

The core claim of PRISM is "inference is a converging process, not a single
function evaluation": perception, memory, reasoning and action are all
gradient descent on one energy E. PRISM-U makes that claim literal on *both*
clocks:

    inner clock s :  x  ←  x − α ⊙ ∂E/∂x        (K steps, thinking)
    outer clock t :  S  ←  S − η_t · ∂E/∂S      (1 step per token, learning)

with one energy per layer and per token t:

    E(x, S) = ½‖u_t − g(x)‖²_Π1                    perception (g nonlinear → non-convex)
            + ½‖W_v x − S q_t‖²_Π2                 memory: cue q_t clamped, state completes it
            + ½‖x − μ_t‖²_Π3                       prior / state transition
            + ½λ‖x‖²

    μ_t = a_t ⊙ x_{t-1} + B u_t                    a_t = σ(·) — selective decay

Consequences that answer the open questions of the 2026-12 summary:

* The outer-clock step ∂E/∂S = −(W_v x* − S k_t) k_tᵀ is the delta rule. Memory writing is therefore *derived* from the same energy and
  is fully differentiable: what to write (W_k, W_v) and how strongly (η_t:
  "salience e" of the LNN ancestor) are learned.            → summary §5.1 / C1
* S is a fixed-size matrix (heads × d_v × d_k), not a growing KV buffer, so
  any recall advantage cannot come from extra cache.         → summary §5.5 / B
* x_0 = μ_t is an amortised guess (System 1). K = 0 *is* a gated linear RNN
  with no memory read; the memory is reachable only through descent. So the
  value of thinking is measured inside one model by sweeping K.  → A1/A4
* g is an MLP, so E is non-convex in x and K has real work to do. → §4 ①
* Training samples K at random, so any K is a valid "thinking budget" at test
  time, and inference can halt per sample when ‖∇E‖ is small.    → A3
"""

import math
from typing import Optional, List, Dict, Any, Tuple

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * x.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()


SCAN_IMPL = "auto"       # "auto" (triton on CUDA, else ratio) | "triton" | "ratio" (chunked cumsum, CPU) | "log" (Heinsen) | "loop"
SCAN_CHUNK = 64  # picard inner solve: two-level scan for T > 2·SCAN_CHUNK (0 = flat)
from .scan_triton import HAVE_TRITON, triton_scan

try:                                      # fused gated-delta-rule kernel (CUDA); exact vs chunk_delta_rule
    import fla.ops.gated_delta_rule as _fla  # noqa: F401
    HAVE_FLA = True
except Exception:
    HAVE_FLA = False
USE_FLA = True   # use fla_delta_rule for the outer clock on CUDA when available

MEM_CHUNK = -1   # -1 = auto (CUDA: 64 up to T=4096, else 128, T4-measured; CPU: 16) · picard outer clock: chunk size of the parallel delta rule (0 = token loop)


@torch.autocast("cuda", enabled=False)
def fla_delta_rule(S0, Q, Kk, V, eta, keep, dtype=None):
    """chunk_delta_rule through flash-linear-attention's fused Triton kernel (CUDA).

    Same recurrence: S_t = keep_t S_{t-1}(I − η_t k_t k_tᵀ) + η_t v_t k_tᵀ is fla's gated delta rule with
    g = log keep, β = η. fla reads after the write (o_t = S_t q_t); PRISM reads before it (r_t = S_{t-1} q_t),
    so the queries are shifted one step left and the outputs one step right (r_0 = S0 q_0).
    fla's state is [K, V] = Sᵀ. Returns (R [B,T,H,dv], S_T) like chunk_delta_rule.
    """
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    dt = dtype or Q.dtype
    Qs = F.pad(Q[:, 1:], (0, 0, 0, 0, 0, 1))
    g = torch.log(keep.float().clamp_min(1e-30))
    c = lambda z: z.to(dt).contiguous()      # fla's kernels index raw memory: views must be made dense
    o, hT = chunk_gated_delta_rule(c(Qs), c(Kk), c(V), g.contiguous(), c(eta), scale=1.0,
                                   initial_state=S0.transpose(-1, -2).float().contiguous(),
                                   output_final_state=True)
    r0 = torch.einsum("bhvk,bhk->bhv", S0.float(), Q[:, 0].float()).unsqueeze(1)
    R = torch.cat([r0.to(o.dtype), o[:, :-1]], 1)
    return R, hT.transpose(-1, -2)


CONV_SHIFT = False   # causal depthwise conv as k shifted multiply-adds (no transposes / cuDNN depthwise call)


def _causal_dwconv(conv, h):
    """y_t = Σ_j w_j h_{t-(k-1)+j} + b, the causal depthwise conv of the sensory buffer. h: [B, T, D]."""
    T = h.shape[1]
    if not CONV_SHIFT:
        return conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2)
    k = conv.weight.shape[-1]
    w = conv.weight.squeeze(1).to(h.dtype)                  # [D, k]
    hp = F.pad(h, (0, 0, k - 1, 0))
    y = hp[:, k - 1:] * w[:, k - 1]
    for j in range(k - 1):
        y = y + hp[:, j:j + T] * w[:, j]
    return y + conv.bias.to(h.dtype) if conv.bias is not None else y


def _sym_norm(G, v, iters: int = 2):
    """‖G‖₂ of a symmetric PSD matrix by power iteration on the persistent vector v (updated in place).
    Matmuls only — capturable in a CUDA graph. Gradient flows through vᵀGv with v held fixed."""
    with torch.no_grad():
        u = v.float()
        for _ in range(iters):
            u = F.normalize(G @ u, dim=0, eps=1e-12)
        v.copy_(torch.where(torch.isfinite(u).all(), u, v))   # never let one bad step poison the state
    return u @ (G @ u)


def _norm2(A, v, iters: int = 2):
    """‖A‖₂ of a rectangular A [m, n] by power iteration on AᵀA (v ∈ ℝⁿ, updated in place)."""
    with torch.no_grad():
        u = v.float()
        for _ in range(iters):
            u = F.normalize(A.t() @ (A @ u), dim=0, eps=1e-12)
        v.copy_(torch.where(torch.isfinite(u).all(), u, v))
    return (A @ u).norm()


@torch.autocast("cuda", enabled=False)
def chunk_delta_rule(S0, Q, Kk, V, eta, keep, C: int = 32):
    """Outer clock in parallel: the gated delta rule S_t = keep_t S_{t-1} + η_t (v_t − keep_t S_{t-1} k_t) k_tᵀ
    with reads r_t = S_{t-1} q_t, evaluated chunkwise (WY form, as in DeltaNet).

    S0 [B,H,dv,dk]; Q,Kk [B,T,H,dk]; V [B,T,H,dv]; eta,keep [B,T,H]. Returns (R [B,T,H,dv], S_T).
    Exactly equal to the token loop; T/C sequential steps instead of T. Always fp32.
    """
    S0, Q, Kk, V, eta, keep = (z.float() for z in (S0, Q, Kk, V, eta, keep))
    Bsz, T, H, dk = Kk.shape
    pad = (-T) % C
    if pad:   # padded tokens: keep=1, η=0, k=q=0 -> no effect on S, reads discarded
        Q, Kk, V = (F.pad(z, (0, 0, 0, 0, 0, pad)) for z in (Q, Kk, V))
        eta = F.pad(eta, (0, 0, 0, pad))
        keep = F.pad(keep, (0, 0, 0, pad), value=1.0)
    N = (T + pad) // C
    # -> [B,H,N,C,*]
    q, k, v = (z.view(Bsz, N, C, H, -1).permute(0, 3, 1, 2, 4) for z in (Q, Kk, V))
    b = eta.view(Bsz, N, C, H).permute(0, 3, 1, 2)
    c = torch.log(keep.clamp_min(1e-30)).view(Bsz, N, C, H).permute(0, 3, 1, 2).cumsum(-1)  # log γ_i
    diff = c.unsqueeze(-1) - c.unsqueeze(-2)                                 # log γ_i/γ_j
    strict = torch.ones(C, C, dtype=torch.bool, device=Kk.device).tril(-1)
    decay = torch.where(strict, diff, torch.full_like(diff, -float("inf"))).exp()  # j<i
    L = b.unsqueeze(-1) * decay * (k @ k.transpose(-1, -2))
    IL = L + torch.eye(C, dtype=L.dtype, device=L.device)
    gam = c.exp()
    W = torch.linalg.solve_triangular(IL, b.unsqueeze(-1) * v, upper=False, unitriangular=True)
    Wk = torch.linalg.solve_triangular(IL, (b * gam).unsqueeze(-1) * k, upper=False, unitriangular=True)
    # reads use S_{i-1}: decay γ_{i-1}/γ_j for j<i, and γ_{i-1} on S0
    c_prev = F.pad(c, (1, 0))[..., :-1]
    rdecay = torch.where(strict, c_prev.unsqueeze(-1) - c.unsqueeze(-2),
                         torch.full_like(diff, -float("inf"))).exp()
    QK = rdecay * (q @ k.transpose(-1, -2))
    tail = (c[..., -1:] - c).exp()                                         # γ_C/γ_j
    # Only the state pass is sequential: U_n = W_n − Wk_n S_nᵀ, S_{n+1} = γ_C S_n + U_nᵀ (tail·k_n).
    # Reads need only the states entering each chunk, so they are one batched product after the loop.
    BH = Bsz * H
    flat = lambda z: z.reshape(BH, N, *z.shape[3:]).unbind(1)
    Wn, Wkn = flat(W), flat(Wk)
    ktl = flat(tail.unsqueeze(-1) * k)                                     # (γ_C/γ_j) k_j
    gC = gam[..., -1].reshape(BH, N, 1, 1).unbind(1)                     # γ_C per chunk
    S = S0.reshape(BH, *S0.shape[2:])
    Ss, Us = [], []
    for n in range(N):
        Ss.append(S)
        U = torch.baddbmm(Wn[n], Wkn[n], S.transpose(-1, -2), alpha=-1.0)  # [BH,C,dv]
        Us.append(U)
        S = torch.baddbmm(gC[n] * S, U.transpose(-1, -2), ktl[n])
    Sall = torch.stack(Ss, 1).view(Bsz, H, N, *S.shape[1:])               # [B,H,N,dv,dk]
    Uall = torch.stack(Us, 1).view(Bsz, H, N, C, -1)
    Rr = c_prev.exp().unsqueeze(-1) * (q @ Sall.transpose(-1, -2)) + QK @ Uall
    R = Rr.permute(0, 2, 3, 1, 4).reshape(Bsz, N * C, H, -1)[:, :T]
    S = S.view(Bsz, H, *S.shape[1:])
    return R, S


EPI_FP16 = True    # episodic SDPA in fp16 when the caller runs under fp16 autocast (tensor cores; T4 fp32 is slow)


def window_retrieve(Q, Kk, V, beta, W: int):
    """See _window_retrieve. Under fp16 autocast on CUDA with EPI_FP16, the attention runs in fp16
    (SDPA accumulates in fp32; queries are unit vectors × β) and the result is returned in fp32."""
    if EPI_FP16 and Q.is_cuda and torch.is_autocast_enabled("cuda"):
        with torch.autocast("cuda", enabled=False):
            return _window_retrieve(Q.half(), Kk.half(), V.half(), beta.half(), W).float()
    with torch.autocast("cuda", enabled=False):
        return _window_retrieve(Q.float(), Kk.float(), V.float(), beta, W)


def _window_retrieve(Q, Kk, V, beta, W: int):
    """Episodic memory: one Hopfield retrieval over the last W observations.

    Modern Hopfield energy E_epi(ξ) = −β⁻¹ log Σ_j exp(β k_jᵀ ξ) + ½‖ξ‖²; its CCCP step from the
    cue q_t is ξ = Σ_j softmax(β k_jᵀ q_t) v_j over the window j ∈ (t−W, t]. The buffer of W
    (k, v) pairs is a fixed-size state, like S. Q, Kk, V: [B, T, H, dh]; beta: [H] → [B, T, H, dh].
    Computed blockwise (each block of W queries sees its own block and the previous one): O(T·W).
    """
    B, T, H, dh = Q.shape
    # autocast is off here; Q, Kk, V share one dtype (fp32, or fp16 via EPI_FP16)
    if W <= 0 or W >= T:     # global episodic memory: the buffer holds the whole context
        q, k, v = ((z * beta.view(1, 1, H, 1) if z is Q else z).transpose(1, 2) for z in (Q, Kk, V))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0).transpose(1, 2)
    if not Q.is_cuda:
        return _window_retrieve_cpu(Q, Kk, V, beta, W)
    N = -(-T // W)
    pad = N * W - T
    def blk(z):
        z = F.pad(z, (0, 0, 0, 0, 0, pad)).view(B, N, W, H, dh).permute(0, 3, 1, 2, 4)
        return z                                             # [B, H, N, W, dh]
    q = blk(Q * beta.view(1, 1, H, 1))
    k, v = blk(Kk), blk(V)
    zero = torch.zeros_like(k[:, :, :1])
    k2 = torch.cat([torch.cat([zero, k[:, :, :-1]], 2), k], 3)      # [B, H, N, 2W, dh]
    v2 = torch.cat([torch.cat([zero, v[:, :, :-1]], 2), v], 3)
    i = torch.arange(W, device=Q.device).view(W, 1)
    j = torch.arange(2 * W, device=Q.device).view(1, 2 * W)
    m = (j > i) & (j <= i + W)                                       # distance 0..W-1, causal
    m = m.view(1, W, 2 * W).repeat(N, 1, 1)
    m[0, :, :W] = False                                              # no block before the first
    out = F.scaled_dot_product_attention(
        q.reshape(B, H * N, W, dh), k2.reshape(B, H * N, 2 * W, dh), v2.reshape(B, H * N, 2 * W, dh),
        attn_mask=m.repeat(H, 1, 1), scale=1.0)
    out = out.view(B, H, N, W, dh).permute(0, 2, 3, 1, 4).reshape(B, N * W, H, dh)
    return out[:, :T]


_BAND_MASKS: Dict[Any, torch.Tensor] = {}


def _band_mask(key, build):
    m = _BAND_MASKS.get(key)
    if m is None:
        m = _BAND_MASKS[key] = build()
    return m


def _window_retrieve_cpu(Q, Kk, V, beta, W: int):
    """Same retrieval as window_retrieve, with additive float masks cached per shape
    (CPU SDPA with a boolean mask runs its slow masked path; measured 1.8x faster)."""
    B, T, H, dh = Q.shape
    if T <= 4 * W:       # short context: one banded T x T attention
        def build():
            i = torch.arange(T, device=Q.device).view(T, 1)
            j = torch.arange(T, device=Q.device).view(1, T)
            band = (j <= i) & (j > i - W)
            return torch.zeros(T, T, device=Q.device, dtype=Q.dtype).masked_fill(~band, float("-inf"))
        mask = _band_mask(("full", T, W, Q.device, Q.dtype), build)
        q = (Q * beta.view(1, 1, H, 1)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, Kk.transpose(1, 2), V.transpose(1, 2),
                                             attn_mask=mask, scale=1.0)
        return out.transpose(1, 2)
    N = -(-T // W)
    pad = N * W - T
    def blk(z):
        return F.pad(z, (0, 0, 0, 0, 0, pad)).view(B, N, W, H, dh).permute(0, 3, 1, 2, 4)
    q = blk(Q * beta.view(1, 1, H, 1))
    k, v = blk(Kk), blk(V)
    zero = torch.zeros_like(k[:, :, :1])
    k2 = torch.cat([torch.cat([zero, k[:, :, :-1]], 2), k], 3)      # [B, H, N, 2W, dh]
    v2 = torch.cat([torch.cat([zero, v[:, :, :-1]], 2), v], 3)
    def build():
        i = torch.arange(W, device=Q.device).view(W, 1)
        j = torch.arange(2 * W, device=Q.device).view(1, 2 * W)
        m = ((j > i) & (j <= i + W)).view(1, W, 2 * W).repeat(N, 1, 1)
        m[0, :, :W] = False
        return torch.zeros(N, W, 2 * W, device=Q.device, dtype=Q.dtype).masked_fill(~m, float("-inf"))
    mask = _band_mask(("blk", N, W, Q.device, Q.dtype), build)
    out = torch.softmax(q @ k2.transpose(-1, -2) + mask, -1) @ v2
    return out.permute(0, 2, 3, 1, 4).reshape(B, N * W, H, dh)[:, :T]


def linear_scan(log_a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """Parallel solve of x_t = a_t ⊙ x_{t-1} + b_t (x_{-1} = x0), all t at once.

    Log-space scan (Heinsen 2023): x_t = e^{c_t} x0 + Σ_{s≤t} e^{c_t − c_s} b_s with
    c = cumsum(log a). Signed b is split into positive / negative parts so every
    sum is a stable logcumsumexp. log_a: [B,T,d] (≤ 0), b: [B,T,d], x0: [B,d].
    """
    if SCAN_IMPL in ("auto", "triton") and b.is_cuda and HAVE_TRITON:
        return triton_scan(log_a.float().exp(), b.float(), x0.float())
    log_a, b, x0 = log_a.float(), b.float(), x0.float()
    T = log_a.shape[1]
    if SCAN_IMPL in ("auto", "ratio") and not b.is_cuda:
        return _RatioScanFn.apply(log_a, b, x0)
    if SCAN_CHUNK and T > 2 * SCAN_CHUNK:
        return _chunked_scan(log_a, b, x0, SCAN_CHUNK)
    return _log_scan(log_a, b, x0)


RATIO_CHUNK = 16   # CPU scan: cumsum inside chunks of this size (exp-of-difference form)


class _RatioScanFn(torch.autograd.Function):
    """x_t = e^{log_a_t} x_{t-1} + b_t with a closed-form backward: the adjoint is the same scan
    run backwards, g_b_t = g_t + a_{t+1} g_b_{t+1}, then g_log_a_t = g_b_t·a_t·x_{t-1}. Saves only
    log_a and the output instead of every intermediate of the chunked forward."""

    @staticmethod
    def forward(ctx, log_a, b, x0):
        with torch.no_grad():
            x = _ratio_scan(log_a, b, x0, RATIO_CHUNK)
        ctx.save_for_backward(log_a, x, x0)
        return x

    @staticmethod
    def backward(ctx, g):
        log_a, x, x0 = ctx.saved_tensors
        la_next = F.pad(log_a[:, 1:], (0, 0, 0, 1))                     # a_{t+1}, 0 past the end
        gb = _ratio_scan(la_next.flip(1), g.flip(1).contiguous(), torch.zeros_like(x0), RATIO_CHUNK).flip(1)
        x_prev = torch.cat([x0.unsqueeze(1), x[:, :-1]], 1)
        ga = gb * torch.exp(log_a) * x_prev
        gx0 = gb[:, 0] * torch.exp(log_a[:, 0])
        return ga, gb, gx0


def _ratio_scan(log_a, b, x0, C):
    """CPU scan without logcumsumexp: inside each chunk of C, x_t = e^{c_t}(Σ_{s≤t} e^{-c_s} b_s)
    with c the in-chunk cumulative log decay (only cumsum + 2 exp per element, ~5× cheaper than
    the log-space scan on CPU). e^{-c} can overflow only if a chunk decays below e^-80; that
    chunk size is then halved (C=1 is the exact plain recursion)."""
    Bsz, T, d = b.shape
    if C <= 1 or T == 1:                                                # plain recursion (exact)
        out, s = [], x0
        for t in range(T):
            s = torch.exp(log_a[:, t]) * s + b[:, t]; out.append(s)
        return torch.stack(out, 1)
    pad = (-T) % C
    if pad:
        log_a, b = F.pad(log_a, (0, 0, 0, pad)), F.pad(b, (0, 0, 0, pad))
    N = (T + pad) // C
    la, bb = log_a.view(Bsz, N, C, d), b.view(Bsz, N, C, d)
    c = torch.cumsum(la, 2)                                             # ≤ 0, bounded by one chunk
    if C > 1 and bool(c[:, :, -1].detach().min() < -80.0):
        return _ratio_scan(log_a[:, :T], b[:, :T], x0, C // 2)
    ec = torch.exp(c)
    local = ec * torch.cumsum(bb * torch.exp(-c), 2)                    # from zero state
    if N == 1:
        return (local + ec * x0[:, None, None]).view(Bsz, C, d)[:, :T]
    after = _ratio_scan(c[:, :, -1], local[:, :, -1], x0, max(C, 2))   # same scan over chunk ends
    prev = torch.cat([x0.unsqueeze(1), after[:, :-1]], 1).unsqueeze(2)  # state entering chunk n
    return (local + ec * prev).view(Bsz, N * C, d)[:, :T]


def _log_scan(log_a, b, x0):
    c = torch.cumsum(log_a, 1)
    tiny = torch.finfo(b.dtype).tiny
    pos = torch.logcumsumexp(torch.log(b.clamp_min(tiny)) - c, 1)
    neg = torch.logcumsumexp(torch.log((-b).clamp_min(tiny)) - c, 1)
    return torch.exp(c) * x0.unsqueeze(1) + torch.exp(c + pos) - torch.exp(c + neg)


def _chunked_scan(log_a, b, x0, C):
    """Two-level scan: log-space scans inside chunks of C (all chunks at once), then one
    scan over the T/C chunk boundaries. Same result; cumulative log-decays stay bounded
    by one chunk (fp32-safe at any T) and the GPU sees B·T/C independent short scans."""
    Bsz, T, d = b.shape
    pad = (-T) % C
    if pad:   # a=1, b=0 past the end: state carried unchanged, outputs dropped
        log_a, b = F.pad(log_a, (0, 0, 0, pad)), F.pad(b, (0, 0, 0, pad))
    N = (T + pad) // C
    la, bb = log_a.view(Bsz * N, C, d), b.view(Bsz * N, C, d)
    local = _log_scan(la, bb, torch.zeros_like(bb[:, 0]))              # from zero state
    cl = torch.cumsum(la, 1)                                            # in-chunk log decay
    ends = local[:, -1].view(Bsz, N, d)
    starts = _log_scan(cl[:, -1].view(Bsz, N, d), ends, x0)             # state after chunk n
    prev = torch.cat([x0.unsqueeze(1), starts[:, :-1]], 1).reshape(Bsz * N, 1, d)
    out = local + torch.exp(cl) * prev
    return out.view(Bsz, N * C, d)[:, :T]


def _token_step(x, S, u, bu, a, q, k, eta, keep,
                W1w, W1b, W2w, W2b, Wv, pi1, pi2, pi3, alpha, lam: float,
                K: int, read: bool, write_evidence: bool):
    """One outer-clock tick for one layer: K descent steps on E, then one write.

    Pure tensor function (no module state) so torch.compile can fuse it.
    Shapes: x [B,d], S [B,H,dv,dk], q/k [B,H,dk], eta/keep [B,H].
    """
    B = x.shape[0]
    mu = a * x + bu
    xx = mu
    R = torch.einsum("bhvk,bhk->bhv", S, q).reshape(B, -1) if (read and K > 0) else None
    for _ in range(K):
        h = torch.tanh(xx @ W1w.t() + W1b)
        eps = u - (h @ W2w.t() + W2b)
        g = -((((pi1 * eps) @ W2w) * (1 - h * h)) @ W1w)
        if R is not None:
            g = g + (pi2 * (xx @ Wv.t() - R)) @ Wv
        g = g + pi3 * (xx - mu) + lam * xx
        xx = xx - alpha * g
    src = mu if write_evidence else xx
    v = (src @ Wv.t()).view_as(q)
    S = keep[..., None, None] * S
    err = v - torch.einsum("bhvk,bhk->bhv", S, k)
    S = S + (eta[..., None] * err).unsqueeze(-1) * k.unsqueeze(-2)
    return xx, S


_COMPILED_STEP = None


def compiled_token_step():
    global _COMPILED_STEP
    if _COMPILED_STEP is None:
        _COMPILED_STEP = torch.compile(_token_step, dynamic=False)
    return _COMPILED_STEP


class EnergyLayer(nn.Module):
    """One PRISM-U layer: a token-wise energy-descent cell with fast-weight memory.

    Args:
        d_model:  width of the residual stream (layer input/output)
        d:        dimension of the latent state x
        emb:      dimension of the observation u (what g(x) must explain)
        heads:    memory heads; S has shape [heads, d_head, d_head]
        d_head:   key/value width per head
        dec_hidden: hidden width of the generative model g
        write:    'learned' (energy-gradient write, trained end-to-end)
                  'frozen'  (fixed Hebbian-like write, no gradient: old PRISM)
                  'none'    (no memory term at all)
    """

    def __init__(self, d_model: int, d: int = 256, emb: int = 128, heads: int = 4,
                 d_head: int = 32, dec_hidden: int = 256, lam: float = 1e-2,
                 alpha_init: float = 0.3, write: str = "learned", momentum: float = 0.0,
                 conv: int = 4, pi2_init: float = 3.0, a_init: float = 0.0,
                 readout_v: bool = True, orth_v: bool = False, write_at: str = "evidence",
                 solver: str = "seq", mlp_mult: float = 0.0, epi_window: int = 0,
                 direct_read: bool = False, shift_key: bool = False, precond: bool = False,
                 delta_read: bool = False, conf_beta: float = 0.0, conf_vocab: int = 256,
                 state_query: bool = False, fp32_descent: bool = False):
        super().__init__()
        self.fp32_descent = fp32_descent
        assert write in ("learned", "frozen", "none")
        self.d, self.emb, self.H, self.dh = d, emb, heads, d_head
        self.lam, self.write, self.momentum = lam, write, momentum
        assert write_at in ("evidence", "state", "obs") and solver in ("seq", "picard")
        assert solver == "seq" or write_at == "obs", "picard solver needs observation-valued writes"
        self.write_at, self.solver = write_at, solver
        self.use_compile = False                           # set by PRISMU(compile=True)

        self.norm_in = nn.LayerNorm(d_model)
        self.read_memory = True                            # False → ablate memory read (eval)
        # picard: backprop only through the last `grad_sweeps` descent sweeps (0 = all).
        # Earlier sweeps only move the state toward the minimum of E (Jacobian-free backprop).
        self.grad_sweeps = 0
        # recompute each descent sweep in backward instead of storing its activations
        # (memory ∝ K·T·d instead of K·T·(d + dec_hidden + …)); same gradients
        self.ckpt_sweeps = False
        # sensory buffer: short causal depthwise conv over the observation stream
        self.conv = (nn.Conv1d(d_model, d_model, conv, padding=conv - 1, groups=d_model)
                     if conv > 1 else None)
        # observation and prior (all depend only on the layer input → precomputed for all t)
        self.u_proj = nn.Linear(d_model, emb)
        self.B_proj = nn.Linear(d_model, d)
        self.a_proj = nn.Linear(d_model, d)               # selective decay a_t
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, a_init)       # σ(2) ≈ 0.88
        # salience (write strength) and forgetting per head — the LNN "e" gate
        self.eta_proj = nn.Linear(d_model, heads)
        self.keep_proj = nn.Linear(d_model, heads)
        nn.init.zeros_(self.eta_proj.weight); nn.init.constant_(self.eta_proj.bias, 0.0)
        nn.init.zeros_(self.keep_proj.weight); nn.init.constant_(self.keep_proj.bias, 4.0)

        # generative model g(x) = W2 tanh(W1 x + b1) + b2   (non-convex energy)
        self.W1 = nn.Linear(d, dec_hidden)
        self.W2 = nn.Linear(dec_hidden, emb)
        # memory: cue q_t and key k_t come from the observation (clamped evidence),
        # the value is read off the state x (what settles)
        if write != "none":
            self.Wqk = nn.Linear(d_model, 2 * heads * d_head, bias=False)
            self.Wv = nn.Linear(d, heads * d_head, bias=False)
            if orth_v:      # W_v W_vᵀ = I → with α·π2 = 1 one step is a Newton step on E_mem
                nn.init.orthogonal_(self.Wv.weight)
            self.log_pi2 = nn.Parameter(torch.full((heads * d_head,), _inv_softplus(pi2_init)))
            if write_at == "obs":       # value written = encoding of the observation itself
                self.We = nn.Linear(d_model, heads * d_head, bias=False)
        # episodic memory: a Hopfield buffer of the last epi_window (k, v) observations. Its
        # retrieval joins S q_t as the target of the same memory term ½‖W_v x − r_t‖²_Π2.
        self.epi_window = epi_window if (write != "none" and write_at == "obs") else 0
        # diagnostic ablation only: also hand the retrieval r_t straight to the readout,
        # bypassing the descent (measures how much the descent loses in transmission)
        # predictive association: store (cue of the previous moment → what was observed next),
        # k'_t = k_{t−1}, so a cue that matches the present retrieves what followed it before
        self.shift_key = shift_key
        self.direct_read = direct_read and write != "none"
        if self.direct_read:
            self.out_r = nn.Linear(heads * d_head, d_model, bias=False)
            nn.init.normal_(self.out_r.weight, std=0.02 / math.sqrt(2))
        self._Rt = None
        self._gate = None
        if self.epi_window:
            self.log_beta = nn.Parameter(torch.full((heads,), math.log(8.0)))
            self.epi_gain = nn.Parameter(torch.ones(heads, 1))
        # precisions (active-inference style) and per-dimension step size
        self.log_pi1 = nn.Parameter(torch.full((emb,), _inv_softplus(1.0)))
        self.log_pi3 = nn.Parameter(torch.full((d,), _inv_softplus(0.5)))
        # precond: step = (α/L) ⊙ ∇E with L ≥ λ_max(∇²E) (spectral majorizer), α ∈ (0,1):
        # every descent step provably lowers E (Gauss-Newton part), so more inner steps never hurt
        # precond="cap": keep the learned α, but never let a step exceed the stability bound
        # α ≤ c/L (gradient descent on an L-smooth E converges for α < 2/L). Inactive while safe,
        # so it costs nothing when the descent is already stable; it binds only when E sharpens.
        self.precond = precond
        if precond and precond != "cap":
            alpha_init = 0.9
        if precond:
            # persistent power-iteration vectors (torch spectral_norm style): SVD-free, so the
            # majorizer can live inside a CUDA graph; refined a little on every forward
            for name, n in (("_pv_g", dec_hidden), ("_pv_w1", d), ("_pv_v", d)):
                self.register_buffer(name, F.normalize(torch.randn(n), dim=0), persistent=False)
        self.alpha_logit = nn.Parameter(torch.full((d,), math.log(alpha_init / (1 - alpha_init))))
        # predictive term (expected surprise): each layer owns a next-observation predictor
        # p(o_{t+1} | x_t) = softmax(W_c x_t), trained by its own next-token CE; E gains
        # β·H[p], so descending E moves x to where the next observation is least uncertain —
        # "prediction is the same descent" (active inference's ambiguity term)
        # state-dependent retrieval: the episodic cue is q_t + W_sq x, re-evaluated every sweep.
        # Inner descent = alternating minimisation of E over (x, retrieval weights): each step of
        # thought re-queries memory with the updated belief — iterative (multi-hop) retrieval, the
        # CCCP of the Hopfield term with the cue moving with x. Without it, the evidence a token
        # sees is fixed and extra sweeps can only re-balance it.
        self.state_query = state_query and epi_window != 0
        if self.state_query:
            self.W_sq = nn.Linear(d, heads * d_head, bias=False)
            nn.init.zeros_(self.W_sq.weight)
        self.conf = conf_beta > 0
        self._conf_X = None
        if self.conf:
            self.W_c = nn.Linear(d, conf_vocab)
            self.log_beta_c = nn.Parameter(torch.tensor(_inv_softplus(conf_beta)))

        # readout: gated projection back to the residual stream
        self.out_proj = nn.Linear(d, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2))
        # read the settled state also through the memory's value lens W_v x
        # (at K=0 this holds no retrieval; as K grows W_v x → S q_t)
        # delta readout: read the first descent step as usual and add a zero-initialised read of what
        # further thinking changed (x_K − x_1). K=1 then reads exactly as before, and deeper descent can
        # only add what the training signal finds useful — one readout no longer has to fit two state
        # distributions (1-step vs fixed point)
        self.delta_read = delta_read
        self._X1 = None
        if delta_read:
            self.out_delta = nn.Linear(d, d_model, bias=False)
            nn.init.zeros_(self.out_delta.weight)
        self.readout_v = readout_v and write != "none"
        if self.readout_v:
            self.out_v = nn.Linear(heads * d_head, d_model, bias=False)
            nn.init.normal_(self.out_v.weight, std=0.02 / math.sqrt(2))
        # optional position-wise SwiGLU after the readout: it acts only on what the descent
        # settled on (the residual stream), never inside E — the energy core is unchanged
        self.mlp = None
        if mlp_mult > 0:
            hid = int(mlp_mult * d_model)
            self.mlp = nn.ModuleDict(dict(norm=nn.LayerNorm(d_model),
                                          w12=nn.Linear(d_model, 2 * hid, bias=False),
                                          w3=nn.Linear(hid, d_model, bias=False)))
            nn.init.normal_(self.mlp.w3.weight, std=0.02 / math.sqrt(2))

    # ---------------------------------------------------------------- #
    def init_state(self, B: int, device, dtype=torch.float32) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = torch.zeros(B, self.d, device=device, dtype=dtype)
        S = (torch.zeros(B, self.H, self.dh, self.dh, device=device, dtype=dtype)
             if self.write != "none" else None)
        return x, S

    def _params(self):
        P = dict(
            pi1=F.softplus(self.log_pi1),
            pi2=F.softplus(self.log_pi2) if self.write != "none" else None,
            pi3=F.softplus(self.log_pi3),
            alpha=torch.sigmoid(self.alpha_logit),
        )
        if self.conf:
            P["beta_c"] = F.softplus(self.log_beta_c)
        if self.precond == "cap":
            P["alpha"] = torch.minimum(P["alpha"], 1.5 / self._majorizer(P))
        elif self.precond:
            P["alpha"] = P["alpha"] / self._majorizer(P)
        return P

    def _majorizer(self, P):
        """Scalar L ≥ λ_max of the Gauss-Newton Hessian of E, for every x and every token:
        J_g = W2 diag(tanh') W1 with tanh' ∈ (0,1] gives ‖J_gᵀΠ1J_g‖ ≤ ‖W2ᵀΠ1W2‖·‖W1‖², and the
        memory and prior terms add ‖W_vᵀΠ2W_v‖ and max π3 + λ. With α ∈ (0,1) per dimension,
        x − (α/L)⊙∇E lowers E by at least ½∇Eᵀ(α/L)∇E on that model: more inner steps never hurt."""
        with torch.autocast(self.W2.weight.device.type, enabled=False):   # spectral norms need fp32
            W2, W1, pi1 = self.W2.weight.float(), self.W1.weight.float(), P["pi1"].float()
            G = (W2 * pi1.unsqueeze(1)).t() @ W2                                  # W2ᵀΠ1W2
            L = _sym_norm(G, self._pv_g) * _norm2(W1, self._pv_w1) ** 2
            if self.write != "none":
                Wv = self.Wv.weight.float()
                L = L + _sym_norm((Wv * P["pi2"].float().unsqueeze(1)).t() @ Wv, self._pv_v)
            L = 1.1 * L      # power iteration approaches ‖·‖₂ from below: keep a safety margin
            return L + P["pi3"].float().max() + self.lam

    def grad_E(self, x, u, mu, R, P, need_E: bool = True):
        """∂E/∂x, computed in closed form (no double backward), plus the energy."""
        B = x.shape[0]
        z = self.W1(x)
        h = torch.tanh(z)
        eps_in = u - self.W2(h)                                   # u − g(x)
        w = (P["pi1"] * eps_in) @ self.W2.weight                  # W2ᵀ Π1 ε
        g = -((w * (1 - h * h)) @ self.W1.weight)                 # −J_gᵀ Π1 ε
        dp = x - mu
        if R is not None:                                         # memory term
            dv = self.Wv(x) - R                                   # W_v x − S q_t
            r = P["pi2"] * dv
            g = g + r @ self.Wv.weight
        g = g + P["pi3"] * dp + self.lam * x
        if self.conf:                                             # β·H[softmax(W_c x)]
            lp = F.log_softmax(self.W_c(x).float(), -1)
            pr = lp.exp()
            Hc = -(pr * lp).sum(-1, keepdim=True)
            g = g + P["beta_c"] * ((-pr * (lp + Hc)).to(x.dtype) @ self.W_c.weight)
        if not need_E:
            return g, None
        E = 0.5 * (P["pi1"] * eps_in * eps_in).sum(-1)
        if R is not None:
            E = E + 0.5 * (r * dv).sum(-1)
        E = E + 0.5 * (P["pi3"] * dp * dp).sum(-1) + 0.5 * self.lam * (x * x).sum(-1)
        if self.conf:
            E = E + P["beta_c"] * Hc.squeeze(-1)
        return g, E

    def think(self, u, mu, R, P, K: int, halt_tol: float = 0.0, trace: bool = False):
        """Inner clock: K steps of (optionally momentum) descent from x0 = μ.

        halt_tol > 0 → per-sample adaptive halting (inference): a sample stops
        once ‖∇E‖/√d < halt_tol. Returns x and the number of steps per sample.
        """
        x = mu
        steps = torch.zeros(x.shape[0], device=x.device)
        energies: List[torch.Tensor] = []
        v = torch.zeros_like(x) if self.momentum > 0 else None
        for _ in range(K):
            g, E = self.grad_E(x, u, mu, R, P, need_E=trace)
            if trace:
                energies.append(E.detach())
            dx = P["alpha"] * g
            if v is not None:
                v = self.momentum * v + dx
                dx = v
            if halt_tol > 0:
                active = (g.norm(dim=-1) / math.sqrt(self.d) > halt_tol).float().unsqueeze(-1)
                dx = dx * active
                steps = steps + active.squeeze(-1)
                if active.sum() == 0:
                    break
            else:
                steps = steps + 1
            x = x - dx
        if trace:
            energies.append(self.grad_E(x, u, mu, R, P)[1].detach())
        return x, steps, energies

    def write_memory(self, x, k, S, eta, keep):
        """Outer clock: one gradient step on E_mem = ½‖W_v x* − S k‖² wrt S (= delta rule)."""
        B = x.shape[0]
        v = self.Wv(x).view(B, self.H, self.dh)
        if self.write == "frozen":                     # old PRISM: fixed rule, no gradient
            v = v.detach()
            eta = torch.full_like(eta, 0.5)
            keep = torch.full_like(keep, 0.999)
        S = keep[..., None, None] * S
        err = v - torch.einsum("bhvk,bhk->bhv", S, k)
        return S + (eta[..., None] * err).unsqueeze(-1) * k.unsqueeze(-2)

    def forward(self, h_seq, K: int, state=None, halt_tol: float = 0.0,
                trace: bool = False, tbptt: int = 0):
        """h_seq: [B, T, d_model] → (h_seq + Δ, new_state, info)."""
        Bsz, T, _ = h_seq.shape
        hn = self.norm_in(h_seq)
        if self.conv is not None:
            hn = hn + F.silu(_causal_dwconv(self.conv, hn))
        # every map from the layer input is one matmul (same parameters, concatenated at
        # run time): u, Bu, a, η, keep, q|k, v_obs and the readout gate
        mods = [self.u_proj, self.B_proj, self.a_proj, self.eta_proj, self.keep_proj, self.gate_proj]
        if self.write != "none":
            mods.append(self.Wqk)
            if self.write_at == "obs":
                mods.append(self.We)
        Wcat = torch.cat([m.weight for m in mods], 0)
        bcat = torch.cat([m.bias if m.bias is not None else m.weight.new_zeros(m.out_features)
                          for m in mods], 0)
        outs = F.linear(hn, Wcat, bcat).split([m.out_features for m in mods], -1)
        U, BU, a_logit, eta_l, keep_l, self._gate = outs[:6]
        A = torch.sigmoid(a_logit)
        self._logA = F.logsigmoid(a_logit)
        ETA = torch.sigmoid(eta_l)
        KEEP = torch.sigmoid(keep_l)
        Q = Kk = None
        if self.write != "none":
            q, k = outs[6].reshape(Bsz, T, 2, self.H, self.dh).unbind(2)
            Q, Kk = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            if self.write == "frozen":
                Kk = Kk.detach()
            if self.shift_key:
                Kk = F.pad(Kk, (0, 0, 0, 0, 1, 0))[:, :T]
        x, S = state if state is not None else self.init_state(Bsz, h_seq.device, h_seq.dtype)
        P = self._params()

        VOBS = (outs[7].reshape(Bsz, T, self.H, self.dh)
                if self.write != "none" and self.write_at == "obs" else None)
        if self.solver == "picard" and not trace:
            return self._forward_picard(h_seq, hn, U, BU, A, ETA, KEEP, Q, Kk, VOBS, x, S, P, K,
                                        halt_tol)

        fast = (self.write_at != "obs" and self.use_compile and not trace and halt_tol == 0 and self.momentum == 0
                and S is not None and self.write == "learned")
        if fast:
            step = compiled_token_step()
            W = (self.W1.weight, self.W1.bias, self.W2.weight, self.W2.bias, self.Wv.weight,
                 P["pi1"], P["pi2"], P["pi3"], P["alpha"], self.lam)
            xs = []
            for t in range(T):
                x, S = step(x, S, U[:, t], BU[:, t], A[:, t], Q[:, t], Kk[:, t],
                            ETA[:, t], KEEP[:, t], *W, K, self.read_memory,
                            self.write_at == "evidence")
                xs.append(x)
                if tbptt and (t + 1) % tbptt == 0:
                    x, S = x.detach(), S.detach()
            steps_all = [torch.full((Bsz,), float(K), device=h_seq.device)] * T
            return self._readout(h_seq, hn, xs, steps_all, None, x, S, trace)

        xs, steps_all, en_all = [], [], []
        EPI = (self.epi_gain * window_retrieve(Q, Kk, VOBS, self.log_beta.exp(), self.epi_window)
               if self.epi_window else None)
        for t in range(T):
            mu = A[:, t] * x + BU[:, t]
            R = None
            if S is not None and self.read_memory and K > 0:   # retrieval S q_t (cue clamped)
                Rq = torch.einsum("bhvk,bhk->bhv", S, Q[:, t])
                if EPI is not None:
                    Rq = Rq + EPI[:, t]
                R = Rq.reshape(Bsz, -1)
            x, steps, en = self.think(U[:, t], mu, R, P, K, halt_tol, trace)
            if S is not None:
                # learn from surprise w.r.t. the evidence (μ_t), not w.r.t. the state the
                # memory itself pulled into place — otherwise the error is self-cancelling
                if self.write_at == "obs":
                    S = self._write_obs(S, VOBS[:, t], Kk[:, t], ETA[:, t], KEEP[:, t])
                else:
                    S = self.write_memory(mu if self.write_at == "evidence" else x,
                                          Kk[:, t], S, ETA[:, t], KEEP[:, t])
            xs.append(x)
            steps_all.append(steps)
            if trace:
                en_all.append(torch.stack(en, -1))
            if tbptt and (t + 1) % tbptt == 0:
                x = x.detach()
                S = S.detach() if S is not None else None
        return self._readout(h_seq, hn, xs, steps_all, en_all, x, S, trace)

    @staticmethod
    def _write_obs(S, v, k, eta, keep):
        S = keep[..., None, None] * S
        err = v - torch.einsum("bhvk,bhk->bhv", S, k)
        return S + (eta[..., None] * err).unsqueeze(-1) * k.unsqueeze(-2)

    def _forward_picard(self, h_seq, hn, U, BU, A, ETA, KEEP, Q, Kk, VOBS, x0, S, P, K,
                        halt_tol: float = 0.0):
        """Parallel-in-time inner clock.

        Write x_t = μ_t + δ_t with μ_t = a_t x_{t-1} + B u_t. One sweep evaluates ∂E/∂x
        for all t at once (one batched matmul), takes the descent step, re-derives
        δ_t = x_t' − μ_t, and re-solves the linear recurrence by a scan. With x_{t-1}
        fixed a sweep equals one sequential descent step; as K grows both converge to
        the per-token argmin chain. Memory writes are observation-valued, so the outer
        clock runs once, independent of x.
        """
        Bsz, T, _ = h_seq.shape
        R = None
        if S is not None:
            if MEM_CHUNK != 0:   # chunkwise-parallel outer clock (exact)
                C = (MEM_CHUNK if MEM_CHUNK > 0 else
                     (64 if T <= 4096 else 128) if Q.is_cuda else 16)   # CPU: 16 measured ~15% faster
                if self.ckpt_sweeps and torch.is_grad_enabled():
                    # outer clock runs once per forward: recomputing it in backward is cheap
                    # and drops its O(T·C) chunk intermediates from the saved activations
                    Rt, S = torch.utils.checkpoint.checkpoint(
                        chunk_delta_rule, S, Q, Kk, VOBS, ETA, KEEP, C, use_reentrant=False)
                elif USE_FLA and HAVE_FLA and Q.is_cuda:
                    Rt, S = fla_delta_rule(S, Q, Kk, VOBS, ETA, KEEP, dtype=torch.float32)
                    Rt = Rt.float()
                else:
                    Rt, S = chunk_delta_rule(S, Q, Kk, VOBS, ETA, KEEP, C)
            else:
                Rs = []
                for t in range(T):
                    Rs.append(torch.einsum("bhvk,bhk->bhv", S, Q[:, t]))
                    S = self._write_obs(S, VOBS[:, t], Kk[:, t], ETA[:, t], KEEP[:, t])
                Rt = torch.stack(Rs, 1)
            self._Rmem = Rt
            if self.epi_window and not self.state_query:
                if self.ckpt_sweeps and torch.is_grad_enabled():
                    epi = torch.utils.checkpoint.checkpoint(
                        window_retrieve, Q, Kk, VOBS, self.log_beta.exp(), self.epi_window,
                        use_reentrant=False)
                else:
                    epi = window_retrieve(Q, Kk, VOBS, self.log_beta.exp(), self.epi_window)
                Rt = Rt + self.epi_gain * epi
            if self.read_memory and K > 0:
                R = Rt.reshape(Bsz * T, -1)
            self._Rt = Rt.reshape(Bsz, T, -1) if self.direct_read else None

        logA = self._logA

        def scan(b):
            if SCAN_IMPL != "loop":
                return linear_scan(logA, b, x0)
            h, out = x0, []
            for t in range(T):
                h = A[:, t] * h + b[:, t]
                out.append(h)
            return torch.stack(out, 1)

        if self.ckpt_sweeps and torch.is_grad_enabled():
            X = X0 = torch.utils.checkpoint.checkpoint(scan, BU, use_reentrant=False)
        else:
            X = X0 = scan(BU)                   # K=0: the amortized guess
        Uf = U.reshape(Bsz * T, -1)
        if halt_tol > 0 and self.state_query:
            halt_tol = 0.0      # adaptive halting not wired for state-dependent retrieval
        if halt_tol > 0:
            # adaptive inner clock, per position: a token stops descending once its
            # ‖∂E/∂x‖/√d < tol (its δ_t is held; μ_t still follows the moving x_{t-1})
            active = torch.ones(Bsz, T, 1, device=X.device, dtype=X.dtype)
            nsteps = torch.zeros(Bsz, T, device=X.device)
            for _ in range(K):
                g = self._grad_at(X, x0, A, BU, Uf, R, P, Bsz, T)
                res = g.norm(dim=-1, keepdim=True) / math.sqrt(self.d)
                active = active * (res >= halt_tol).to(X.dtype)
                if not active.any():
                    break
                nsteps += active.squeeze(-1)
                X = self._sweep(X, x0, A, BU, Uf, R, P, scan, Bsz, T, g=g, mask=active)
                if self.delta_read and self._X1 is None:
                    self._X1 = X
            if self.delta_read and self._X1 is None:
                self._X1 = X
            steps = list(nsteps.unbind(1))
            return self._readout(h_seq, hn, X, steps, None, X[:, -1], S, False)
        if (self.use_compile and self.training and SCAN_IMPL != "loop" and self.grad_sweeps == 0
                and not self.state_query
                and not self.ckpt_sweeps and not self.delta_read
                and X.is_cuda and not _COMPILE_BROKEN):
            # fuse all K sweeps (grad_E + scan) into a few kernels (training shapes only)
            try:
                Xc = _compiled_sweeps()(self, X, x0, A, logA, BU, Uf, R, P, K, Bsz, T)
            except Exception as e:   # inductor failure: fall back to eager, once and for all
                _mark_compile_broken(e)
            else:
                steps = [torch.full((Bsz,), float(K), device=h_seq.device)] * T
                return self._readout(h_seq, hn, Xc, steps, None, Xc[:, -1], S, False)
        nograd = K - self.grad_sweeps if (self.grad_sweeps > 0 and self.training) else 0
        sq = self.state_query and S is not None and self.read_memory and K > 0
        for i in range(K):
            if sq:   # re-query episodic memory with the current belief x
                Qx = F.normalize(Q + self.W_sq(X).view(Bsz, T, self.H, self.dh), dim=-1)
                epi = window_retrieve(Qx, Kk, VOBS, self.log_beta.exp(), self.epi_window)
                R = (self._Rmem + self.epi_gain * epi).reshape(Bsz * T, -1)
            if i == nograd and nograd > 0:
                # straight-through to the amortized guess, so it still learns to land near x*
                X = X.detach() + (X0 - X0.detach())
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= nograd):
                if self.ckpt_sweeps and torch.is_grad_enabled():
                    X = torch.utils.checkpoint.checkpoint(
                        self._sweep, X, x0, A, BU, Uf, R, P, scan, Bsz, T, use_reentrant=False)
                else:
                    X = self._sweep(X, x0, A, BU, Uf, R, P, scan, Bsz, T)
            if i == 0 and self.delta_read:
                X1 = X
        if self.delta_read:
            self._X1 = X if K == 0 else X1
        steps = [torch.full((Bsz,), float(K), device=h_seq.device)] * T
        return self._readout(h_seq, hn, X, steps, None, X[:, -1], S, False)

    def _grad_at(self, X, x0, A, BU, Uf, R, P, Bsz, T):
        Xprev = torch.cat([x0.unsqueeze(1), X[:, :-1]], 1)
        MU = A * Xprev + BU
        g, _ = self.grad_E(X.reshape(Bsz * T, -1), Uf, MU.reshape(Bsz * T, -1), R, P, need_E=False)
        return g.view_as(X)

    def _sweep(self, X, x0, A, BU, Uf, R, P, scan, Bsz, T, g=None, mask=None):
        """One parallel descent sweep on E for all t, then re-solve x_t = μ_t + δ_t by the scan."""
        if getattr(self, "fp32_descent", False) and torch.is_autocast_enabled(X.device.type):
            # the inner clock in fp32 under fp16 autocast: E's descent must not overflow (T4 has no bf16)
            f = lambda t: t.float() if torch.is_tensor(t) else t
            with torch.autocast(X.device.type, enabled=False):
                return self._sweep(f(X), f(x0), f(A), f(BU), f(Uf), f(R), P, scan, Bsz, T, g=f(g), mask=f(mask))
        Xprev = torch.cat([x0.unsqueeze(1), X[:, :-1]], 1)
        MU = A * Xprev + BU
        if g is None:
            g, _ = self.grad_E(X.reshape(Bsz * T, -1), Uf, MU.reshape(Bsz * T, -1), R, P, need_E=False)
            g = g.view_as(X)
        step = P["alpha"] * g
        if mask is not None:
            step = step * mask
        return scan(BU + X - step - MU)

    def _readout(self, h_seq, hn, xs, steps_all, en_all, x, S, trace):
        Bsz, T, _ = h_seq.shape
        X = xs if torch.is_tensor(xs) else torch.stack(xs, 1)
        X1, self._X1 = self._X1, None
        if self.conf:
            self._conf_X = X
        Xr = X if X1 is None else X1
        y = self.out_proj(rms_norm(Xr))
        if X1 is not None:
            y = y + self.out_delta(X - X1)
        if self.readout_v:
            V = self.Wv(Xr).view(Bsz, T, self.H, self.dh)
            y = y + self.out_v(rms_norm(V).reshape(Bsz, T, -1))
        if self._Rt is not None:
            y = y + self.out_r(rms_norm(self._Rt))
            self._Rt = None
        gate, self._gate = self._gate, None
        out = y * F.silu(gate if gate is not None else self.gate_proj(hn))
        if self.mlp is not None:
            h1 = h_seq + out
            a, b = self.mlp.w12(self.mlp.norm(h1)).chunk(2, -1)
            out = out + self.mlp.w3(F.silu(a) * b)
        info = {"steps": torch.stack(steps_all, 1)}
        if trace:
            info["energy"] = torch.stack(en_all, 1)     # [B, T, K+1]
        return h_seq + out, (x, S), info


def _picard_sweeps(layer, X, x0, A, logA, BU, Uf, R, P, K: int, Bsz: int, T: int):
    for _ in range(K):
        X = layer._sweep(X, x0, A, BU, Uf, R, P, lambda b: linear_scan(logA, b, x0), Bsz, T)
    return X


_COMPILED_SWEEPS = None
_COMPILE_BROKEN = False


def _mark_compile_broken(e):
    global _COMPILE_BROKEN
    _COMPILE_BROKEN = True
    print(f"[prism] torch.compile of picard sweeps failed, using eager: {type(e).__name__}", flush=True)


def _compiled_sweeps():
    global _COMPILED_SWEEPS
    if _COMPILED_SWEEPS is None:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)  # one graph per (K, shape)
        _COMPILED_SWEEPS = torch.compile(_picard_sweeps, dynamic=False)
    return _COMPILED_SWEEPS


class PRISMU(nn.Module):
    """Stack of EnergyLayers = hierarchical predictive coding with residual stream."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2,
                 K: int = 4, K_train: Optional[Tuple[int, int]] = None,
                 tie_embeddings: bool = True, compile: bool = False, **layer_kw):
        super().__init__()
        self.vocab_size, self.K = vocab_size, K
        self.K_train = K_train if K_train is not None else (K, K)
        self.K_hi_prob = None     # if set: K_train[1] with this probability, else K_train[0]
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList([EnergyLayer(d_model, **layer_kw) for _ in range(n_layers)])
        for l in self.layers:
            l.use_compile = compile
        self._layer_kw, self._d_model, self._compile = dict(layer_kw), d_model, compile
        self.norm_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.head.weight = self.embed.weight

    def sample_K(self) -> int:
        lo, hi = self.K_train
        if self.K_hi_prob is not None:
            # mostly the cheap step, sometimes the deeper one: keeps "more K is safe" for ~the cost of K_lo
            return hi if float(torch.rand(())) < self.K_hi_prob else lo
        return int(torch.randint(lo, hi + 1, (1,)).item())

    def forward(self, tokens, K: Optional[int] = None, state=None, halt_tol: float = 0.0,
                trace: bool = False, tbptt: int = 0) -> Dict[str, Any]:
        if K is None:
            K = self.sample_K() if self.training else self.K
        h = self.embed(tokens)
        states, infos = [], []
        for i, layer in enumerate(self.layers):
            h, st, info = layer(h, K, None if state is None else state[i], halt_tol, trace, tbptt)
            states.append(st)
            infos.append(info)
        logits = self.head(self.norm_f(h))
        out = {"logits": logits, "state": states,
               "steps": torch.stack([i["steps"] for i in infos], 0)}   # [L, B, T]
        if trace:
            out["energy"] = [i["energy"] for i in infos]
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def zero_init_residual(self, start: int = 0):
        """Zero every path from layers[start:] into the residual stream (ReZero-style): each such layer
        starts as the identity and training decides how much its descent adds. Stabilises deep stacks."""
        for layer in self.layers[start:]:
            for name in ("out_proj", "out_v", "out_r", "out_delta"):
                m = getattr(layer, name, None)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.weight)
            if layer.mlp is not None:
                nn.init.zeros_(layer.mlp.w3.weight)

    @torch.no_grad()
    def grow_layer(self, copy_last: bool = False, preserve: bool = True, split_noise: float = 0.0) -> "EnergyLayer":
        """Autonomous growth: append one EnergyLayer that starts as the identity on the residual stream.

        Every path from the new layer into the stream (out_proj, out_v, out_r, out_delta, MLP w3) starts at
        zero, so the model computes exactly the same function right after growing; training then decides
        how much the new descent contributes. Returns the new layer (its parameters must be given to the
        optimizer)."""
        ref = next(self.parameters())
        layer = EnergyLayer(self._d_model, **self._layer_kw).to(device=ref.device, dtype=ref.dtype)
        layer.use_compile = self._compile
        if copy_last:     # start the new descent from the last layer's learned energy (stacking init)
            layer.load_state_dict(self.layers[-1].state_dict())
            if split_noise > 0:   # break the copy symmetry (as grow_heads' split): matrices += noise·std·randn
                for prm in layer.parameters():
                    if prm.dim() >= 2 and prm.abs().sum() > 0:
                        prm.add_(torch.randn_like(prm) * prm.std() * split_noise)
        for name in (("out_proj", "out_v", "out_r", "out_delta") if preserve else ()):
            m = getattr(layer, name, None)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
        if layer.mlp is not None and preserve:
            nn.init.zeros_(layer.mlp.w3.weight)
        if hasattr(self.layers[-1], "grad_sweeps"):
            layer.grad_sweeps = self.layers[-1].grad_sweeps
        self.layers.append(layer)
        return layer

    @torch.no_grad()
    def grow_heads(self, n_new: int, layers=None, init: str = "zero", split_noise: float = 1.0) -> list:
        """Autonomous memory growth: add n_new fast-memory heads to each layer (or to `layers`).

        A new head enters E only through its rows of W_v (memory term ½‖W_v x − r‖²_Π2) and leaves only
        through its columns of out_v / out_r. Those start at zero, so the new head's energy term is constant
        in x and its readout is zero: the model computes exactly the same function after growing. Its cue,
        key, write and forget gates start like a fresh head's. Parameters are replaced, so the optimizer
        must be rebuilt afterwards. Returns the grown layers.

        init="quiet" instead gives the new head fresh random W_v rows but near-zero precision Π2 (softplus
        ≈ 1e-4) and zero readout columns: the head already writes a real memory and its read already gets a
        gradient, while its energy term barely touches x, so the function is preserved up to ~Π2. The head is
        an "uncertain new memory" whose precision is learned up. "zero" keeps W_v rows at zero (exact).
        (Random readout columns with zero W_v were tried: exact too, but W_v's gradient explodes ~300×.)
        init="split" duplicates existing heads instead (Net2Net-style): each copy keeps the parent's key, value
        and gates, both halves of the pair carry half the parent's precision Π2 and half its readout, so E and
        the output are unchanged; small key noise breaks the symmetry so the two copies can specialise."""
        grown = []
        for li in (range(len(self.layers)) if layers is None else layers):
            L = self.layers[li]
            if L.write == "none" or n_new <= 0:
                continue
            H, dh, H2 = L.H, L.dh, L.H + n_new
            assert not L.direct_read, "direct_read normalises r over all heads: growth would not preserve it"
            ref = L.Wv.weight

            def rows(lin, new_rows, blocks=1):
                """Linear with extra output rows; the output is `blocks` equal chunks, each grown."""
                W = lin.weight.view(blocks, -1, lin.in_features)
                W = torch.cat([W, new_rows.view(blocks, -1, lin.in_features).to(W)], 1)
                m = nn.Linear(lin.in_features, W.shape[0] * W.shape[1], bias=lin.bias is not None).to(ref)
                m.weight.copy_(W.reshape(-1, lin.in_features))
                if lin.bias is not None:
                    m.bias.copy_(torch.cat([lin.bias.view(blocks, -1),
                                            new_rows.new_zeros(blocks, new_rows.shape[0] // blocks)], 1).view(-1))
                return m

            def cols(lin):
                m = nn.Linear(lin.in_features + n_new * dh, lin.out_features, bias=lin.bias is not None).to(ref)
                m.weight.zero_(); m.weight[:, :lin.in_features].copy_(lin.weight)
                if lin.bias is not None:
                    m.bias.copy_(lin.bias)
                return m

            if init == "split":
                self._split_heads(L, n_new, H, dh, noise=split_noise)
                grown.append(L)
                continue
            fresh = nn.Linear(L.Wqk.in_features, 2 * n_new * dh, bias=False).to(ref)
            L.Wqk = rows(L.Wqk, fresh.weight, blocks=2)
            quiet = init == "quiet"
            L.Wv = rows(L.Wv, nn.Linear(L.Wv.in_features, n_new * dh, bias=False).to(ref).weight if quiet
                        else torch.zeros(n_new * dh, L.Wv.in_features))
            new_pi2 = (L.log_pi2.new_full((n_new * dh,), _inv_softplus(1e-4)) if quiet
                       else L.log_pi2[-dh:].clone().repeat(n_new))
            L.log_pi2 = nn.Parameter(torch.cat([L.log_pi2, new_pi2]))
            if hasattr(L, "We"):
                L.We = rows(L.We, nn.Linear(L.We.in_features, n_new * dh, bias=False).to(ref).weight)
            eta = rows(L.eta_proj, torch.zeros(n_new, L.eta_proj.in_features))
            keep = rows(L.keep_proj, torch.zeros(n_new, L.keep_proj.in_features))
            keep.bias[H:] = 4.0
            L.eta_proj, L.keep_proj = eta, keep
            if L.epi_window:
                L.log_beta = nn.Parameter(torch.cat([L.log_beta, L.log_beta.new_full((n_new,), math.log(8.0))]))
                L.epi_gain = nn.Parameter(torch.cat([L.epi_gain, L.epi_gain.new_ones(n_new, 1)]))
            if getattr(L, "state_query", False):
                L.W_sq = rows(L.W_sq, torch.zeros(n_new * dh, L.W_sq.in_features))
            for name in ("out_v", "out_r"):
                if isinstance(getattr(L, name, None), nn.Linear):
                    setattr(L, name, cols(getattr(L, name)))
            L.H = H2
            grown.append(L)
        return grown

    @staticmethod
    def _split_heads(L, n_new: int, H: int, dh: int, noise: float = 1e-2):
        """Duplicate heads 0..n_new-1 of layer L (see grow_heads(init="split"))."""
        assert n_new <= H, "split can at most double the heads"
        src = torch.arange(n_new)
        dims = (src[:, None] * dh + torch.arange(dh)).reshape(-1)          # feature rows of the parent heads

        def dup_rows(lin, idx, blocks=1, jitter=0.0):
            W = lin.weight.view(blocks, -1, lin.in_features)
            extra = W[:, idx].clone()
            if jitter:
                extra += jitter * W.std() * torch.randn_like(extra)
            m = nn.Linear(lin.in_features, W.shape[0] * (W.shape[1] + len(idx)), bias=lin.bias is not None).to(W)
            m.weight.copy_(torch.cat([W, extra], 1).reshape(-1, lin.in_features))
            if lin.bias is not None:
                b = lin.bias.view(blocks, -1)
                m.bias.copy_(torch.cat([b, b[:, idx]], 1).reshape(-1))
            return m

        L.Wqk = dup_rows(L.Wqk, dims, blocks=2, jitter=noise)
        L.Wv = dup_rows(L.Wv, dims)
        if hasattr(L, "We"):
            L.We = dup_rows(L.We, dims)
        L.eta_proj = dup_rows(L.eta_proj, src)
        L.keep_proj = dup_rows(L.keep_proj, src)
        half = torch.log(torch.expm1(F.softplus(L.log_pi2[dims]) / 2))       # softplus⁻¹(Π2 / 2)
        lp = L.log_pi2.detach().clone(); lp[dims] = half
        L.log_pi2 = nn.Parameter(torch.cat([lp, half]))
        if L.epi_window:
            L.log_beta = nn.Parameter(torch.cat([L.log_beta, L.log_beta[src]]))
            L.epi_gain = nn.Parameter(torch.cat([L.epi_gain, L.epi_gain[src]]))
        if getattr(L, "state_query", False):
            L.W_sq = dup_rows(L.W_sq, dims)
        for name in ("out_v", "out_r"):
            lin = getattr(L, name, None)
            if isinstance(lin, nn.Linear):
                W = lin.weight.clone(); W[:, dims] /= 2
                m = nn.Linear(lin.in_features + len(dims), lin.out_features, bias=lin.bias is not None).to(W)
                m.weight.copy_(torch.cat([W, W[:, dims]], 1))
                if lin.bias is not None:
                    m.bias.copy_(lin.bias)
                setattr(L, name, m)
        L.H = H + n_new

    def state_floats(self) -> int:
        """Recurrent state carried per sequence (x and S over all layers)."""
        n = 0
        for l in self.layers:
            n += l.d + (l.H * l.dh * l.dh if l.write != "none" else 0)
        return n
