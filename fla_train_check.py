"""Kaggle check: does training with the fla outer clock stay finite?  usage: fla_train_check.py MODE [steps]
MODE in {graph, eager, graph_ref}: GraphedTrainer+fla, eager AMP+fla, GraphedTrainer with the reference kernel.
Reports the first non-finite step and the gate statistics fed to the kernel around it."""
import math, sys, time
import torch, torch.nn.functional as F
import prism.unified as U
import exp_lm, prof_gpu
from prism.train_utils import GraphedTrainer
from stage20_gpu_scaleup import load_enwik8_split

import json
mode = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 800
over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
warm = int(sys.argv[4]) if len(sys.argv) > 4 else 400
dev = torch.device("cuda"); torch.manual_seed(0)
tr_data = torch.frombuffer(bytearray(load_enwik8_split(20_000_000, 100_000)[0]), dtype=torch.uint8).long()
gen = torch.Generator().manual_seed(0)
khp = float(over.pop("_khp", 0.10))
m = exp_lm.build("prismu", prof_gpu.cfg_10m(**over)).to(dev).train()
m.K_hi_prob = khp
lastK = [None]
_sk = m.sample_K
def sample_K():
    lastK[0] = _sk(); return lastK[0]
m.sample_K = sample_K
U.USE_FLA = mode != "graph_ref"
stats = {}
_orig = U.fla_delta_rule
def spy(S0, Q, Kk, V, eta, keep, dtype=None):
    if not torch.cuda.is_current_stream_capturing():
        g = torch.log(keep.float().clamp_min(1e-30))
        stats.update(keep_min=keep.min().item(), g_min=g.min().item(), eta_max=eta.max().item(),
                     k_norm=Kk.float().norm(dim=-1).max().item(), v_max=V.float().abs().max().item(),
                     q_norm=Q.float().norm(dim=-1).max().item())
    R, S = _orig(S0, Q, Kk, V, eta, keep, dtype)
    if not torch.cuda.is_current_stream_capturing():
        stats.update(R_finite=bool(torch.isfinite(R).all()), S_finite=bool(torch.isfinite(S).all()))
    return R, S
U.fla_delta_rule = spy
opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01, betas=(0.9, 0.95))
scaler = torch.amp.GradScaler("cuda")
trainer = GraphedTrainer(m, (16, 256), dev, amp=True) if mode.startswith("graph") else None
t0 = time.time(); bad = 0
for step in range(1, steps + 1):
    for g in opt.param_groups:
        g["lr"] = 2e-3 * min(1.0, step / warm)
    b = exp_lm.batches(tr_data, 16, 256, gen).to(dev)
    if trainer:
        logits = trainer(b[:, :-1].contiguous())
    else:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = m(b[:, :-1], K=m.sample_K())["logits"].float()
    loss = F.cross_entropy(logits.reshape(-1, 256), b[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    pfin = all(torch.isfinite(p).all() for p in m.parameters())
    if step % 250 == 0 or not math.isfinite(loss.item()) or not pfin:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            _ = m(b[:4, :-1], K=1)      # eager probe of the kernel inputs
        print(f"{mode} step {step} K {lastK[0]} loss {loss.item()/math.log(2):.3f} gn {gn.item():.3g} scale {scaler.get_scale():.0f} "
              f"params_finite {pfin} {stats} ({time.time()-t0:.0f}s)", flush=True)
    if not math.isfinite(loss.item()) or not pfin:
        bad += 1
        if bad >= 5 or not pfin:
            print(f"{mode}: NON-FINITE at step {step}", flush=True); break
else:
    print(f"{mode}: finite through {steps} steps", flush=True)
