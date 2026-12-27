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
    tr = GraphedTrainer(model, (cfg.B, cfg.T), dev)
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


target = P()().num_params()
tf_d = min(range(32, 1025, 8 * TF_HEADS // 4), key=lambda d: abs(TransformerLM(256, d, LAYERS, heads=TF_HEADS).num_params() - target))
run("transformer", lambda: TransformerLM(256, tf_d, LAYERS, heads=TF_HEADS))
run("prismu full (K 1-2)", P())
run("prismu K=1 fixed", P(K=1, K_train=(1, 1)))
run("prismu K=2 fixed", P(K=2, K_train=(2, 2)))
run("prismu no epi", P(epi_window=0))
run("prismu no mlp", P(mlp_mult=0.0))
for c in (16, 32, 128):
    run(f"prismu MEM_CHUNK={c}", P(), lambda c=c: setattr(U, "MEM_CHUNK", c))
U.MEM_CHUNK = -1
run("prismu no conv", P(conv=0))

# eager profile of one step
m = P()().to(dev).train()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
x = torch.randint(0, 256, (cfg.B, cfg.T + 1), device=dev)
for l in m.layers:
    l.use_compile = False
for _ in range(3):
    loss = F.cross_entropy(m(x[:, :-1], K=2)["logits"].reshape(-1, 256), x[:, 1:].reshape(-1)); loss.backward()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        loss = F.cross_entropy(m(x[:, :-1], K=2)["logits"].reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
