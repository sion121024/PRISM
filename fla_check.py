"""Kaggle check: fla gated-delta-rule kernel vs PRISM chunk_delta_rule (values, grads, speed) on this GPU."""
import subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)
import torch
from prism.unified import chunk_delta_rule, fla_delta_rule
torch.manual_seed(0)
dev = "cuda"
print(torch.cuda.get_device_name(), torch.__version__, flush=True)
B, T, H, dk, dv = 16, 256, 8, 32, 32
def inputs():
    Q = torch.nn.functional.normalize(torch.randn(B, T, H, dk, device=dev), dim=-1)
    K = torch.nn.functional.normalize(torch.randn(B, T, H, dk, device=dev), dim=-1)
    V = torch.randn(B, T, H, dv, device=dev)
    eta = torch.rand(B, T, H, device=dev)
    keep = torch.rand(B, T, H, device=dev) * 0.5 + 0.5
    S0 = torch.randn(B, H, dv, dk, device=dev) * 0.1
    return [z.requires_grad_() for z in (S0, Q, K, V, eta, keep)]
xs = inputs()
R1, S1 = chunk_delta_rule(*xs, C=64)
(R1.square().sum() + S1.square().sum()).backward()
g1 = [z.grad.clone() for z in xs]
for z in xs: z.grad = None
for dt in (torch.float32, torch.float16):
    try:
        R2, S2 = fla_delta_rule(*xs, dtype=dt)
        (R2.float().square().sum() + S2.float().square().sum()).backward()
        g2 = [z.grad.clone() for z in xs]
        for z in xs: z.grad = None
        rel = lambda a, b: float((a.float() - b.float()).norm() / (b.float().norm() + 1e-12))
        print(f"fla {dt}: R rel {rel(R2, R1):.2e} S rel {rel(S2, S1):.2e} grads",
              [f"{rel(a, b):.1e}" for a, b in zip(g2, g1)], flush=True)
    except Exception as e:
        print(f"fla {dt}: FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
def bench(fn, n=50):
    for _ in range(5):
        R, S = fn(); (R.float().sum() + S.float().sum()).backward()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        R, S = fn(); (R.float().sum() + S.float().sum()).backward()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000
print("chunk_delta_rule C64 fwd+bwd ms:", round(bench(lambda: chunk_delta_rule(*xs, C=64)), 2), flush=True)
for dt in (torch.float32, torch.float16):
    try:
        print(f"fla {dt} fwd+bwd ms:", round(bench(lambda: fla_delta_rule(*xs, dtype=dt)), 2), flush=True)
    except Exception as e:
        print(f"fla bench {dt} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
