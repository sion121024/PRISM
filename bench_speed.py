"""
Training-step wall-clock, every model under the same CUDA-graph trainer (fair).

  python bench_speed.py --device cuda
"""

import argparse, time
import torch
import torch.nn.functional as F

import prism.unified as U
from prism.unified import PRISMU
from prism.train_utils import GraphedTrainer
from baselines.seq_models import MambaLM, GatedDeltaLM, TransformerLM


def bench(model, B, T, device, iters):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = GraphedTrainer(model, (B, T), device)
    x = torch.randint(0, 256, (B, T + 1), device=device)
    times = []
    for i in range(iters + 4):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        logits = tr(x[:, :-1].contiguous())
        loss = F.cross_entropy(logits.reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=False); loss.backward(); opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 4:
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
    pic = dict(kw, solver="picard", write_at="obs")
    rows = [
        ("prismu seq K=4", "log", lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **kw)),
        ("prismu picard K=4 logscan", "log", lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 loopscan", "loop", lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=2 logscan", "log", lambda: PRISMU(256, 256, 3, K=2, K_train=(2, 2), **pic)),
        ("transformer", "log", lambda: TransformerLM(256, 304, 3)),
        ("gdn", "log", lambda: GatedDeltaLM(256, 344, 3, 4, 32)),
        ("mamba", "log", lambda: MambaLM(256, 256, 3)),
    ]
    for name, scan, mk in rows:
        U.SCAN_IMPL = scan
        torch.manual_seed(0)
        m = mk()
        t0 = time.time()
        try:
            s = bench(m, a.B, a.T, dev, a.iters)
            print(f"{name:28s} params={m.num_params():>9,}  {s*1000:8.1f} ms/step  "
                  f"{a.B*a.T/s:9.0f} tok/s  (setup {time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"{name:28s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
