"""Kaggle check: whole PRISM-U model with the fla outer clock vs the reference chunk_delta_rule:
eager loss/grads, eval forward, and the CUDA-graph training path."""
import subprocess, sys
import torch, torch.nn.functional as F
import prism.unified as U
import exp_lm, prof_gpu
from prism.train_utils import GraphedTrainer
torch.manual_seed(0)
dev = torch.device("cuda")
print("HAVE_FLA", U.HAVE_FLA, flush=True)
m = exp_lm.build("prismu", prof_gpu.cfg_10m()).to(dev)
x = torch.randint(0, 256, (16, 257), device=dev)
def loss_grads(use_fla, K=1, amp=False):
    U.USE_FLA = use_fla
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        lg = m(x[:, :-1], K=K)["logits"]
    loss = F.cross_entropy(lg.float().reshape(-1, 256), x[:, 1:].reshape(-1))
    loss.backward()
    return loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
for K in (1, 4):
    for amp in (False, True):
        l0, g0 = loss_grads(False, K, amp); l1, g1 = loss_grads(True, K, amp)
        print(f"K={K} amp={amp}: loss ref {l0:.5f} fla {l1:.5f}  grad rel {float((g1-g0).norm()/g0.norm()):.2e}", flush=True)
m.eval()
with torch.no_grad():
    U.USE_FLA = False; a = m(x[:8, :-1], K=2)["logits"]
    U.USE_FLA = True; b = m(x[:8, :-1], K=2)["logits"]
print("eval logits rel", float((a - b).norm() / a.norm()), flush=True)
m.train(); m.K_train = (1, 1)
tr = GraphedTrainer(m, (16, 256), dev, amp=True)
for use in (False, True):
    U.USE_FLA = use
    tr.graphs.clear()
    torch.manual_seed(1)
    lg = tr(x[:, :-1].contiguous())
    print(f"graph USE_FLA={use}: loss {F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1)).item():.5f}", flush=True)
