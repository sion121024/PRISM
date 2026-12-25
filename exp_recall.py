"""
PRISM-U associative-recall study — answers A1 / A3 / B / C1 of the 2026-12 plan.

Models (roughly parameter-matched, all with fixed-size recurrent state):
  prismu        PRISM-U, learned energy-gradient write, K_train ~ U{1..K}
  prismu_k0     same, trained and run with K=0 (amortised guess only: no
                descent → memory never read). Floor for "does thinking help".
  prismu_frozen same as prismu, but frozen (non-learned) write rule  → C1
  gdn           Gated DeltaNet: same memory, read directly, no energy → B
  mamba         stacked Mamba (pure PyTorch, sequential)
  legacy        2026-12 PRISM (sliding KV buffer memory) for reference

Then, on the trained prismu: inference K sweep (A1) and adaptive halting (A3).

  python exp_recall.py --smoke
  python exp_recall.py --device cuda --pairs 8,16,24,32 --seeds 3
"""

import argparse, gc, json, math, time
import torch
import torch.nn.functional as F

from prism.unified import PRISMU
from baselines.seq_models import MambaLM, GatedDeltaLM, TransformerLM
from prism.train_utils import GraphedTrainer
from tasks import AssocRecallDataset


def build(name, vocab, cfg):
    dm, L, K = cfg.d_model, cfg.layers, cfg.K
    common = dict(d=cfg.d, emb=cfg.emb, heads=cfg.heads, d_head=cfg.d_head,
                  dec_hidden=cfg.dec_hidden, conv=cfg.conv, pi2_init=cfg.pi2_init,
                  alpha_init=cfg.alpha_init, a_init=cfg.a_init,
                  orth_v=cfg.orth, solver=cfg.solver,
                  write_at="obs" if cfg.solver == "picard" else cfg.write_at,
                  epi_window=getattr(cfg, "epi", 0), shift_key=getattr(cfg, "shift_key", False),
                  mlp_mult=getattr(cfg, "mlp", 0.0))
    if name == "prismu":
        m = PRISMU(vocab, dm, L, K=K, K_train=(1, K), write="learned", **common)
        for i in (int(j) for j in getattr(cfg, "global_layers", "").split(",") if j != ""):
            m.layers[i].epi_window = -1     # hybrid: global episodic (Hopfield) layer
        return m
    if name == "prismu_k0":
        return PRISMU(vocab, dm, L, K=0, K_train=(0, 0), write="learned", **common)
    if name == "prismu_frozen":
        return PRISMU(vocab, dm, L, K=K, K_train=(1, K), write="frozen", **common)
    if name == "prismu_selfwrite":   # write at the settled state (self-confirming) — ablation
        c = dict(common, write_at="state", solver="seq")
        return PRISMU(vocab, dm, L, K=K, K_train=(1, K), write="learned", **c)
    if name == "gdn":
        return GatedDeltaLM(vocab, cfg.gdn_d, L, heads=cfg.heads, d_head=cfg.d_head)
    if name == "mamba":
        return MambaLM(vocab, cfg.mamba_d, L)
    if name == "transformer":
        return TransformerLM(vocab, cfg.tf_d, L, heads=cfg.heads)
    if name == "legacy":
        from prism import PRISMLangModel
        from tasks.assoc_recall import AssocRecallModel
        base = PRISMLangModel(vocab_size=vocab, d=cfg.legacy_d, emb_dim=64, K=4,
                              memory_mode="sliding", mem_rank=16, mem_scale=4.0,
                              use_urec=True, simple_prior=True)
        return AssocRecallModel(base, val_vocab_offset=cfg.key_vocab)
    raise ValueError(name)


def recall_logits(model, name, tok, lab, cfg, trainer=None, **kw):
    if name == "legacy":
        return model(tok, lab)["logits"]
    lo = cfg.key_vocab
    # lab [B] -> one query at the last position; lab [B,m] -> m queries at the last m positions
    sl = slice(-1, None) if lab.dim() == 1 else slice(-lab.shape[1], None)
    if trainer is not None:
        lg = trainer(tok)[:, sl, lo:lo + cfg.val_vocab]
        return (lg[:, 0] if lab.dim() == 1 else lg), {}
    out = model(tok, **kw)
    lg = out["logits"][:, sl, lo:lo + cfg.val_vocab]
    return (lg[:, 0] if lab.dim() == 1 else lg), out


def evaluate(model, name, loader, cfg, device, **kw):
    model.eval()
    correct = n = 0
    steps = []
    with torch.no_grad():
        for tok, lab in loader:
            tok, lab = tok.to(device), lab.to(device)
            r = recall_logits(model, name, tok, lab, cfg, **kw)
            logits = r[0] if isinstance(r, tuple) else r
            if isinstance(r, tuple) and "steps" in r[1]:
                steps.append(r[1]["steps"].float().mean().item())
            correct += (logits.argmax(-1) == lab).sum().item()
            n += lab.numel()
    return correct / n, (sum(steps) / len(steps) if steps else None)


def train(model, name, loader, vloader, cfg, device):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    total = cfg.epochs * len(loader)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=total, pct_start=0.1)
    best, curve, t0 = 0.0, [], time.time()
    trainer = None
    if device.type == "cuda" and name != "legacy" and not cfg.no_graph:
        model.train()
        trainer = GraphedTrainer(model, (cfg.batch_size, loader.dataset[0][0].numel()), device)
    for ep in range(cfg.epochs):
        model.train()
        for tok, lab in loader:
            tok, lab = tok.to(device), lab.to(device)
            r = recall_logits(model, name, tok, lab, cfg, trainer)
            logits = r[0] if isinstance(r, tuple) else r
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step(); sch.step()
        acc, _ = evaluate(model, name, vloader, cfg, device)
        best = max(best, acc)
        curve.append(round(acc, 4))
    return best, curve, time.time() - t0, model


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", default="prismu,prismu_k0,prismu_frozen,gdn,mamba,legacy")
    p.add_argument("--pairs", default="8,16,24")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--epi", type=int, default=0, help="PRISM-U episodic window (0 = none)")
    p.add_argument("--shift_key", action="store_true", help="memory stores (k_{t-1} -> v_t)")
    p.add_argument("--mlp", type=float, default=0.0)
    p.add_argument("--global_layers", default="")
    p.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip (1.0 starves deep stacks)")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--key_vocab", type=int, default=32)
    p.add_argument("--val_vocab", type=int, default=32)
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--d_model", type=int, default=96)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--emb", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d_head", type=int, default=16)
    p.add_argument("--dec_hidden", type=int, default=96)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--gdn_d", type=int, default=0, help="0 = auto param-match")
    p.add_argument("--mamba_d", type=int, default=0, help="0 = auto param-match")
    p.add_argument("--tf_d", type=int, default=0, help="0 = auto param-match")
    p.add_argument("--gen_pairs", default="", help="eval on more pairs than trained, e.g. 16,24,32")
    p.add_argument("--no_graph", action="store_true")
    p.add_argument("--conv", type=int, default=4)
    p.add_argument("--a_init", type=float, default=0.0)
    p.add_argument("--orth", action="store_true")
    p.add_argument("--write_at", default="evidence")
    p.add_argument("--solver", default="seq", choices=["seq", "picard"])
    p.add_argument("--pi2_init", type=float, default=3.0)
    p.add_argument("--alpha_init", type=float, default=0.3)
    p.add_argument("--legacy_d", type=int, default=384)
    p.add_argument("--k_sweep", default="0,1,2,4,8,16")
    p.add_argument("--out", default="results_recall.json")
    p.add_argument("--smoke", action="store_true")
    return p


def match_dims(cfg, vocab):
    """Width of each baseline so its parameter count matches PRISM-U."""
    target = build("prismu", vocab, cfg).num_params()
    for key, cls in (("gdn_d", lambda d: GatedDeltaLM(vocab, d, cfg.layers, cfg.heads, cfg.d_head)),
                     ("mamba_d", lambda d: MambaLM(vocab, d, cfg.layers)),
                     ("tf_d", lambda d: TransformerLM(vocab, d, cfg.layers, heads=cfg.heads))):
        if getattr(cfg, key) == 0:
            setattr(cfg, key, min(range(32, 513, 8), key=lambda d: abs(cls(d).num_params() - target)))


def main():
    cfg = make_parser().parse_args()
    if cfg.smoke:
        cfg.pairs, cfg.n_train, cfg.n_val, cfg.epochs = "4", 512, 128, 1
        cfg.batch_size, cfg.key_vocab, cfg.val_vocab = 64, 8, 8
    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "cpu"
    device = torch.device(cfg.device)
    vocab = cfg.key_vocab + cfg.val_vocab + 1
    models = cfg.models.split(",")

    match_dims(cfg, vocab)
    info = {}
    for m in models:
        mm = build(m, vocab, cfg)
        n = mm.model.num_params() if m == "legacy" else mm.num_params()
        st = mm.state_floats() if hasattr(mm, "state_floats") else None
        info[m] = {"params": n, "state_floats": st}
        print(f"{m:14s} params={n:7d} state={st}")

    results = {"config": vars(cfg), "models": info, "runs": []}
    for npairs in [int(x) for x in cfg.pairs.split(",")]:
        for seed in range(cfg.seed0, cfg.seed0 + cfg.seeds):
            ds = AssocRecallDataset(cfg.n_train, npairs, cfg.key_vocab, cfg.val_vocab, seed=1000 + seed)
            vd = AssocRecallDataset(cfg.n_val, npairs, cfg.key_vocab, cfg.val_vocab, seed=99)
            loader = ds.get_loader(cfg.batch_size)
            vloader = vd.get_loader(256, shuffle=False)
            for m in models:
                torch.manual_seed(seed)
                model = build(m, vocab, cfg)
                best, curve, sec, model = train(model, m, loader, vloader, cfg, device)
                run = {"model": m, "n_pairs": npairs, "seed": seed, "best_acc": best,
                       "curve": curve, "sec": round(sec, 1)}
                if m in ("prismu", "prismu_frozen", "prismu_selfwrite"):
                    sweep = {}
                    for Kinf in [int(k) for k in cfg.k_sweep.split(",")]:
                        sweep[Kinf] = round(evaluate(model, m, vloader, cfg, device, K=Kinf)[0], 4)
                    run["k_sweep"] = sweep
                    halt = {}
                    for tol in (0.3, 0.1, 0.03):
                        acc, st = evaluate(model, m, vloader, cfg, device, K=16, halt_tol=tol)
                        halt[str(tol)] = {"acc": round(acc, 4), "mean_steps": round(st, 2)}
                    run["halting"] = halt
                    for l in model.layers:
                        l.read_memory = False
                    run["no_memory_read"] = round(evaluate(model, m, vloader, cfg, device)[0], 4)
                    for l in model.layers:
                        l.read_memory = True
                gen = {}
                for gp in [int(x) for x in cfg.gen_pairs.split(",") if x] if cfg.gen_pairs else []:
                    if gp <= npairs or m == "legacy" or gp > cfg.key_vocab:   # keys are distinct
                        continue
                    gd = AssocRecallDataset(1000, gp, cfg.key_vocab, cfg.val_vocab, seed=77)
                    gen[gp] = round(evaluate(model, m, gd.get_loader(250, shuffle=False), cfg, device)[0], 4)
                if gen:
                    run["length_gen"] = gen
                results["runs"].append(run)
                del model; gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(json.dumps({k: v for k, v in run.items() if k != "curve"}), flush=True)
                with open(cfg.out, "w") as f:
                    json.dump(results, f, indent=1)

    # ---- summary ---- #
    print("\n== summary (best val acc, mean over seeds) ==")
    for npairs in sorted({r["n_pairs"] for r in results["runs"]}):
        row = []
        for m in models:
            accs = [r["best_acc"] for r in results["runs"] if r["model"] == m and r["n_pairs"] == npairs]
            mu = sum(accs) / len(accs)
            sd = (sum((a - mu) ** 2 for a in accs) / max(1, len(accs) - 1)) ** 0.5
            row.append(f"{m}={mu:.3f}±{sd:.3f}")
        print(f"n_pairs={npairs}: " + "  ".join(row))


if __name__ == "__main__":
    main()
