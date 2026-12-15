"""
Training-step wall-clock: PRISM-U eager vs compiled vs baselines (same LM config).

  python bench_speed.py --device cuda
"""

import argparse, time
import torch
import torch.nn.functional as F

from prism.unified import PRISMU
from baselines.seq_models import MambaLM, GatedDeltaLM


def bench(model, B, T, device, iters):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (B, T + 1), device=device)
    times = []
    for i in range(iters + 3):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = model(x[:, :-1])
        loss = F.cross_entropy(out["logits"].reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 3:
            times.append(time.time() - t)
    return sum(times) / len(times)


class _FixedK(torch.nn.Module):
    def __init__(self, m, K):
        super().__init__()
        self.m, self.K = m, K

    def forward(self, tokens):
        return self.m(tokens, K=self.K)["logits"]


def bench_graphed(model, K, B, T, device, iters):
    """Whole forward+backward captured as one CUDA graph (static shapes, fixed K)."""
    model.to(device).train()
    x = torch.randint(0, 256, (B, T + 1), device=device)
    inp = x[:, :-1].contiguous()
    g = torch.cuda.make_graphed_callables(_FixedK(model, K), (inp,), num_warmup_iters=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, capturable=True)
    times = []
    for i in range(iters + 3):
        torch.cuda.synchronize(); t = time.time()
        logits = g(inp)
        loss = F.cross_entropy(logits.reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=False); loss.backward(); opt.step()
        torch.cuda.synchronize()
        if i >= 3:
            times.append(time.time() - t)
    return sum(times) / len(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--B", type=int, default=64)
    p.add_argument("--T", type=int, default=128)
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    kw = dict(d=256, emb=128, heads=4, d_head=32, dec_hidden=256)
    rows = [
        ("prismu K=4 eager", lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **kw)),
        ("prismu K=4 compiled", lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), compile=True, **kw)),
        ("prismu K=2 compiled", lambda: PRISMU(256, 256, 3, K=2, K_train=(2, 2), compile=True, **kw)),
        ("prismu K=0 compiled", lambda: PRISMU(256, 256, 3, K=0, K_train=(0, 0), compile=True, **kw)),
        ("gdn", lambda: GatedDeltaLM(256, 344, 3, 4, 32)),
        ("mamba", lambda: MambaLM(256, 256, 3)),
    ]
    if dev.type == "cuda":
        for comp in (False, True):
            for K in (4, 2):
                torch.manual_seed(0)
                m = PRISMU(256, 256, 3, K=K, K_train=(K, K), compile=comp, **kw)
                t0 = time.time()
                try:
                    s = bench_graphed(m, K, a.B, a.T, dev, a.iters)
                    print(f"prismu K={K} graphed{' +compile' if comp else ''}: {s*1000:8.1f} ms/step  "
                          f"{a.B*a.T/s:9.0f} tok/s  (capture {time.time()-t0:.0f}s)", flush=True)
                except Exception as e:
                    print(f"prismu K={K} graphed{' +compile' if comp else ''} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    for name, mk in rows:
        torch.manual_seed(0)
        m = mk()
        t0 = time.time()
        s = bench(m, a.B, a.T, dev, a.iters)
        print(f"{name:22s} params={m.num_params():>9,}  {s*1000:8.1f} ms/step  "
              f"{a.B*a.T/s:9.0f} tok/s  (incl. warmup {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
