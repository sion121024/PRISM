"""
Where does a PRISM-U training step spend its time at short context (block 512)?
Times variants with the CUDA-graph trainer, then profiles one eager step.

  python prof_short.py --device cuda
"""
import argparse, time, torch, torch.nn.functional as F
import prism.unified as U
from prism.unified import PRISMU
from prism.train_utils import GraphedTrainer
from baselines.seq_models import TransformerLM

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--B", type=int, default=32)
p.add_argument("--T", type=int, default=512)
p.add_argument("--size", default="small", choices=["small", "36m"])
p.add_argument("--amp", action="store_true", help="fp16 autocast, as in the GPU training runs")
p.add_argument("--only", default="", help="time one variant (used internally: one process per variant)")
cfg = p.parse_args()
dev = torch.device(cfg.device)
base = dict(d=256, emb=128, heads=4, d_head=32, dec_hidden=256, solver="picard", write_at="obs",
            mlp_mult=2.6667, epi_window=128, shift_key=True)
D_MODEL, LAYERS, TF_HEADS = 256, 3, 4
if cfg.size == "36m":   # the 36M run config (kaggle_queue.sh 6/7), batch 8 × 512
    base = dict(d=384, emb=192, heads=12, d_head=32, dec_hidden=576, solver="picard", write_at="obs",
                mlp_mult=2.6667, epi_window=512, shift_key=True, precond="cap")
    D_MODEL, LAYERS, TF_HEADS = 640, 6, 8


def step_ms(model, n=20):
    model.train()
    tr = GraphedTrainer(model, (cfg.B, cfg.T), dev, amp=cfg.amp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (cfg.B, cfg.T + 1), device=dev)
    def one():
        lg = tr(x[:, :-1].contiguous())
        loss = F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for _ in range(12):
        one()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        one()
    torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 2**30
    return (time.time() - t) / n * 1000, mem


def P(**kw):
    return lambda: PRISMU(256, D_MODEL, LAYERS, **{**dict(K=2, K_train=(1, 2)), **base, **kw})


def run(name, mk, setup=lambda: None):
    setup()
    torch.cuda.reset_peak_memory_stats()
    m = mk().to(dev)
    ms, mem = step_ms(m)
    print(f"{name:34s} {ms:7.1f} ms/step  peak {mem:.2f} GB", flush=True)
    del m; torch.cuda.empty_cache()


def mix():          # the training K mix of the GPU runs: K=1, 10% K=4
    m = P(K=4, K_train=(1, 4))()
    m.K_hi_prob = 0.1
    return m


def variants():
    target = P()().num_params()
    tf_d = min(range(32, 1025, 8 * TF_HEADS // 4),
               key=lambda d: abs(TransformerLM(256, d, LAYERS, heads=TF_HEADS).num_params() - target))
    v = {"transformer": (lambda: TransformerLM(256, tf_d, LAYERS, heads=TF_HEADS), lambda: None),
         "prismu run mix (K1, 10% K4)": (mix, lambda: None),
         "prismu K=1 fixed": (P(K=1, K_train=(1, 1)), lambda: None),
         "prismu K=4 fixed": (P(K=4, K_train=(4, 4)), lambda: None),
         "prismu K=1 fp32_descent": (P(K=1, K_train=(1, 1), fp32_descent=True), lambda: None),
         "prismu K=1 no epi": (P(K=1, K_train=(1, 1), epi_window=0), lambda: None),
         "prismu K=1 no mlp": (P(K=1, K_train=(1, 1), mlp_mult=0.0), lambda: None),
         "prismu K=1 no conv": (P(K=1, K_train=(1, 1), conv=0), lambda: None),
         "prismu K=1 no precond": (P(K=1, K_train=(1, 1), precond=False), lambda: None)}
    fp16 = lambda: setattr(U, "EPI_FP16", True)
    v["prismu K=1 EPI_FP16"] = (P(K=1, K_train=(1, 1)), fp16)
    v["prismu run mix + EPI_FP16"] = (mix, fp16)
    for c in (32, 128):
        v[f"prismu K=1 MEM_CHUNK={c}"] = (P(K=1, K_train=(1, 1)), lambda c=c: setattr(U, "MEM_CHUNK", c))
    return v


if cfg.only:
    mk, setup = variants()[cfg.only]
    run(cfg.only, mk, setup)
    raise SystemExit
import subprocess, sys
if dev.type == "cuda":   # parity of the fp16 episodic attention (unit-norm q, k; beta as trained, up to ~20)
    g = torch.Generator(device="cpu").manual_seed(0)
    H, dh = base["heads"], base["d_head"]
    Qr, Kr = (F.normalize(torch.randn(cfg.B, cfg.T, H, dh, generator=g), dim=-1).to(dev) for _ in range(2))
    Vr = torch.randn(cfg.B, cfg.T, H, dh, generator=g).to(dev)
    for bmax in (2.0, 20.0):
        beta = (torch.rand(H, generator=g) * bmax).to(dev)
        ref = U.window_retrieve(Qr, Kr, Vr, beta, base["epi_window"])
        U.EPI_FP16 = True
        with torch.autocast("cuda", dtype=torch.float16):
            out = U.window_retrieve(Qr, Kr, Vr, beta, base["epi_window"])
        U.EPI_FP16 = False
        print(f"EPI_FP16 parity (beta<= {bmax}): max abs err {(out - ref).abs().max().item():.2e}, "
              f"rel {((out - ref).norm() / ref.norm()).item():.2e}", flush=True)
for name in variants():   # one process each: CUDA-graph pools are not returned to the allocator
    subprocess.run([sys.executable] + sys.argv + ["--only", name])

# eager profile of one step
m = P()().to(dev).train()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
x = torch.randint(0, 256, (cfg.B, cfg.T + 1), device=dev)
for l in m.layers:
    l.use_compile = False
ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp)
for _ in range(3):
    with ac():
        lg = m(x[:, :-1], K=1)["logits"].float()
    loss = F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1)); loss.backward()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        with ac():
            lg = m(x[:, :-1], K=1)["logits"].float()
        loss = F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
