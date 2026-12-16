"""
Diagnose a train/eval gap: does the CUDA-graph + compiled training path compute
the same loss as the eager eval path, for the same weights, batch and K?

  python diag_trainval.py --device cuda
"""
import argparse, math, torch, torch.nn.functional as F
import prism.unified as U
from prism.unified import PRISMU
from prism.train_utils import GraphedTrainer, _Logits
from baselines.seq_models import TransformerLM
from stage20_gpu_scaleup import load_enwik8_split

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--block", type=int, default=1024)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--steps", type=int, default=600)
p.add_argument("--mlp", type=float, default=2.6667)
cfg = p.parse_args()
dev = torch.device(cfg.device)
tr, va = load_enwik8_split(5_000_000, 300_000)
train = torch.frombuffer(bytearray(tr), dtype=torch.uint8).long()
val = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()
gen = torch.Generator().manual_seed(0)

def batch(data, g=gen):
    idx = torch.randint(0, len(data) - cfg.block - 1, (cfg.bs,), generator=g)
    return torch.stack([data[i:i + cfg.block + 1] for i in idx.tolist()]).to(dev)

def ce(lg, b):
    return F.cross_entropy(lg.reshape(-1, 256).float(), b[:, 1:].reshape(-1)).item() / math.log(2)

torch.manual_seed(0)
m = PRISMU(256, 256, 3, K=2, K_train=(1, 2), d=256, emb=128, heads=4, d_head=32, dec_hidden=256,
           solver="picard", write_at="obs", mlp_mult=cfg.mlp).to(dev)
tf_d = min(range(32, 1025, 8), key=lambda d: abs(TransformerLM(256, d, 3, heads=4).num_params() - m.num_params()))
models = {"prismu": m, "transformer": TransformerLM(256, tf_d, 3, heads=4).to(dev)}

fixed_tr = [batch(train, torch.Generator().manual_seed(100 + i)) for i in range(4)]
fixed_va = [batch(val, torch.Generator().manual_seed(200 + i)) for i in range(4)]

for name, model in models.items():
    print(f"\n== {name} params={model.num_params():,}", flush=True)
    model.train()
    trainer = GraphedTrainer(model, (cfg.bs, cfg.block), dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01, betas=(0.9, 0.95))
    for step in range(1, cfg.steps + 1):
        b = batch(train)
        lg = trainer(b[:, :-1].contiguous())
        loss = F.cross_entropy(lg.reshape(-1, 256), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 200 == 0:
            print(f"  step {step} loss_bpc={loss.item()/math.log(2):.3f}", flush=True)
    Ks = (1, 2) if name == "prismu" else (None,)
    for K in Ks:
        kw = {} if K is None else {"K": K}
        for tag, bs_ in (("train", fixed_tr), ("val", fixed_va)):
            r = {}
            # 1) graphed training path (exact graph used during training)
            if name == "prismu":
                key = K
            else:
                key = None
            g = trainer.graphs.get(key)
            if g is not None:
                with torch.no_grad():
                    r["graph"] = sum(ce(g(b[:, :-1].contiguous()), b) for b in bs_) / len(bs_)
            model.train()
            with torch.no_grad():
                r["train_mode"] = sum(ce(_Logits(model, K)(b[:, :-1]), b) for b in bs_) / len(bs_)
            if name == "prismu":
                for l in model.layers: l.use_compile = False
                with torch.no_grad():
                    r["train_eager"] = sum(ce(model(b[:, :-1], **kw)["logits"], b) for b in bs_) / len(bs_)
                for l in model.layers: l.use_compile = True
            model.eval()
            with torch.no_grad():
                r["eval"] = sum(ce(model(b[:, :-1], **kw)["logits"], b) for b in bs_) / len(bs_)
                r["eval_bs1"] = sum(ce(torch.cat([model(b[i:i+1, :-1], **kw)["logits"] for i in range(b.shape[0])]), b)
                                    for b in bs_) / len(bs_)
            model.train()
            print(f"  K={K} {tag}: " + " ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
