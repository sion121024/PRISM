"""
Training-step wall-clock, every model under the same CUDA-graph trainer (fair).

  python bench_speed.py --device cuda
"""

import argparse, gc, time
import torch
import torch.nn.functional as F

import prism.unified as U
from prism.unified import PRISMU
from prism.train_utils import GraphedTrainer
from baselines.seq_models import MambaLM, GatedDeltaLM, TransformerLM


def bench(model, B, T, device, iters, compile=True, amp=False):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = GraphedTrainer(model, (B, T), device, compile=compile, amp=amp)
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
    p.add_argument("--profile", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--rows", default="", help="comma substrings: only run matching rows")
    a = p.parse_args()
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    kw = dict(d=256, emb=128, heads=4, d_head=32, dec_hidden=256)
    pic = dict(kw, solver="picard", write_at="obs")
    target = PRISMU(256, 256, 3, **pic).num_params()
    match = lambda cls: min(range(64, 1025, 8), key=lambda d: abs(cls(d).num_params() - target))
    tf_d = match(lambda d: TransformerLM(256, d, 3))
    gdn_d = match(lambda d: GatedDeltaLM(256, d, 3, 4, 32))
    mb_d = match(lambda d: MambaLM(256, d, 3))
    # (name, scan impl, memory chunk, ctor)
    rows = [
        ("prismu seq K=4", "log", 32, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **kw)),
        ("prismu picard K=4 c32 nocompile", "log", -32, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 memloop", "log", 0, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 chunk32", "log", 32, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 auto", "log", -1, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 chunk64", "log", 64, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=4 c32 loopscan", "loop", 32, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=2 chunk32", "log", 32, lambda: PRISMU(256, 256, 3, K=2, K_train=(2, 2), **pic)),
        ("prismu picard K=1 chunk32", "log", 32, lambda: PRISMU(256, 256, 3, K=1, K_train=(1, 1), **pic)),
        ("prismu picard K=4 triton", "triton", -1, lambda: PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic)),
        ("prismu picard K=1 triton", "triton", -1, lambda: PRISMU(256, 256, 3, K=1, K_train=(1, 1), **pic)),
        (f"transformer d={tf_d}", "log", 32, lambda: TransformerLM(256, tf_d, 3)),
        (f"gdn d={gdn_d}", "log", 32, lambda: GatedDeltaLM(256, gdn_d, 3, 4, 32)),
        (f"mamba d={mb_d}", "log", 32, lambda: MambaLM(256, mb_d, 3)),
    ]
    if a.rows:
        rows = [r for r in rows if any(k in r[0] for k in a.rows.split(","))]
    for name, scan, chunk, mk in rows:
        U.SCAN_IMPL, U.MEM_CHUNK = scan, (chunk if chunk == -1 else abs(chunk))
        torch.manual_seed(0)
        m = mk()
        t0 = time.time()
        try:
            s = bench(m, a.B, a.T, dev, a.iters, compile=chunk >= 0 or chunk == -1, amp=a.amp)
            print(f"{name:32s} params={m.num_params():>9,}  {s*1000:8.1f} ms/step  "
                  f"{a.B*a.T/s:9.0f} tok/s  (setup {time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"{name:32s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        del m; gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if a.profile and dev.type == "cuda":
        # where does a picard training step spend its GPU time? (eager, no graph)
        U.SCAN_IMPL, U.MEM_CHUNK = "auto", -1
        m = PRISMU(256, 256, 3, K=4, K_train=(4, 4), **pic).to(dev).train()
        x = torch.randint(0, 256, (a.B, a.T + 1), device=dev)
        for _ in range(2):
            F.cross_entropy(m(x[:, :-1])["logits"].reshape(-1, 256), x[:, 1:].reshape(-1)).backward()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            F.cross_entropy(m(x[:, :-1])["logits"].reshape(-1, 256), x[:, 1:].reshape(-1)).backward()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)

if __name__ == "__main__":
    main()
