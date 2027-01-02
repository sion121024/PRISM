"""GPU probe (36M, block 512, B 8, fp16 autocast): which dtype reaches the episodic SDPA, and clean
step times for CONV_SHIFT and the K mix with both CUDA graphs warmed.

  python probe_epi.py --device cuda
"""
import argparse, time, torch, torch.nn.functional as F
import prism.unified as U
from prism.unified import PRISMU
from prism.train_utils import GraphedTrainer

p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda"); p.add_argument("--only", default="")
cfg = p.parse_args(); dev = torch.device(cfg.device)
base = dict(d=384, emb=192, heads=12, d_head=32, dec_hidden=576, solver="picard", write_at="obs",
            mlp_mult=2.6667, epi_window=512, shift_key=True, precond="cap")
B, T = 8, 512

_sdpa = F.scaled_dot_product_attention
def spy(q, k, v, *a, **kw):
    print(f"  SDPA q {tuple(q.shape)} {q.dtype} k {k.dtype} v {v.dtype} autocast={torch.is_autocast_enabled('cuda')}",
          flush=True)
    return _sdpa(q, k, v, *a, **kw)

def mk(K, lo, hi, prob):
    m = PRISMU(256, 640, 6, K=K, K_train=(lo, hi), **base).to(dev)
    m.K_hi_prob = prob
    return m

def time_it(m, n=40, warm=30):
    m.train(); tr = GraphedTrainer(m, (B, T), dev, amp=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (B, T + 1), device=dev)
    def one():
        lg = tr(x[:, :-1].contiguous())
        loss = F.cross_entropy(lg.reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for _ in range(warm): one()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): one()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000

V = {"K1": (lambda: mk(1, 1, 1, 0.0), None), "K1 conv_shift": (lambda: mk(1, 1, 1, 0.0), "CONV_SHIFT"),
     "mix K4 10%": (lambda: mk(4, 1, 4, 0.1), None), "mix K2 10%": (lambda: mk(2, 1, 2, 0.1), None),
     "K1 epi fp32": (lambda: mk(1, 1, 1, 0.0), "EPI32")}
if cfg.only:
    f, flag = V[cfg.only]
    if flag == "CONV_SHIFT": U.CONV_SHIFT = True
    if flag == "EPI32": U.EPI_FP16 = False
    print(f"{cfg.only:16s} {time_it(f()):7.1f} ms/step", flush=True); raise SystemExit

print("torch", torch.__version__, torch.cuda.get_device_name(0))
m = mk(1, 1, 1, 0.0); m.train()
for l in m.layers: l.use_compile = False
F.scaled_dot_product_attention = spy
x = torch.randint(0, 256, (B, T), device=dev)
with torch.autocast("cuda", dtype=torch.float16):
    out = m(x, K=1)
print("eager fwd ok"); F.scaled_dot_product_attention = _sdpa
import subprocess, sys
for name in V:
    subprocess.run([sys.executable] + sys.argv + ["--only", name])
