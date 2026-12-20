"""
Two-hop associative recall: does thinking (inner descent) add information?

Facts "a b" (a→b) from m disjoint chains x0→x1→x2 are shown in random order, then a hop
marker (H1/H2) and a query entity. H1: answer f(q); H2: answer f(f(q)). One-hop needs one
retrieval; two-hop needs a retrieval whose cue is the result of the first — impossible in a
single feed-forward read with a fixed cue, natural for iterative retrieval (state_query: every
descent sweep re-queries memory with the current belief x).

  python exp_hop.py --models prismu,prismu_sq,transformer --chains 4
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F

from prism.unified import PRISMU
from baselines.seq_models import TransformerLM, GatedDeltaLM, MambaLM


def make_data(n, m, E, gen, hops=2):
    """m disjoint chains x0→…→x_hops; facts shuffled; query 'H_h q' asks for f^h(q).
    Half the queries use the maximal hop count, the rest are spread over 1..hops−1."""
    L = hops + 1
    seqs, labs, hs = [], [], []
    for _ in range(n):
        ent = torch.randperm(E, generator=gen)[:L * m].view(m, L)
        facts = torch.cat([ent[:, j:j + 2] for j in range(hops)], 0)       # hops·m facts (a, b)
        facts = facts[torch.randperm(hops * m, generator=gen)]
        c = int(torch.randint(m, (1,), generator=gen))
        if hops == 1 or bool(torch.rand((), generator=gen) < 0.5):
            h = hops
        else:
            h = int(torch.randint(1, hops, (1,), generator=gen))
        j = int(torch.randint(L - h, (1,), generator=gen))
        q, a = ent[c, j], ent[c, j + h]
        seqs.append(torch.cat([facts.flatten(), torch.tensor([E + h - 1, int(q)])]))
        labs.append(int(a)); hs.append(h)
    return torch.stack(seqs), torch.tensor(labs), torch.tensor(hs)


def build(name, V, cfg):
    common = dict(d=cfg.d, emb=cfg.emb, heads=cfg.heads, d_head=cfg.d_head, dec_hidden=cfg.dec_hidden,
                  solver="picard", write_at="obs", epi_window=-1, shift_key=True, mlp_mult=cfg.mlp)
    if name == "prismu":
        return PRISMU(V, cfg.d_model, cfg.layers, K=cfg.K, K_train=(1, cfg.K), **common)
    if name == "prismu_sq":
        return PRISMU(V, cfg.d_model, cfg.layers, K=cfg.K, K_train=(1, cfg.K), state_query=True, **common)
    if name == "transformer":
        return TransformerLM(V, cfg.tf_d, cfg.layers, heads=cfg.heads)
    if name == "gdn":
        return GatedDeltaLM(V, cfg.gdn_d, cfg.layers, cfg.heads, cfg.d_head)
    if name == "mamba":
        return MambaLM(V, cfg.mamba_d, cfg.layers)
    raise ValueError(name)


def logits_of(model, tok, E, **kw):
    return model(tok, **kw)["logits"][:, -1, :E]


@torch.no_grad()
def evaluate(model, X, Y, Hp, E, **kw):
    model.eval()
    pred = torch.cat([logits_of(model, X[i:i + 256], E, **kw).argmax(-1) for i in range(0, len(X), 256)])
    ok = (pred == Y).float()
    return tuple(round(ok[Hp == h].mean().item(), 4) for h in range(1, int(Hp.max()) + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="prismu,prismu_sq,transformer")
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--E", type=int, default=32)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--n_train", type=int, default=40000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--d_model", type=int, default=96)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--emb", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d_head", type=int, default=16)
    p.add_argument("--dec_hidden", type=int, default=96)
    p.add_argument("--mlp", type=float, default=0.0)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--tf_d", type=int, default=0)
    p.add_argument("--gdn_d", type=int, default=0)
    p.add_argument("--mamba_d", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k_sweep", default="0,1,2,4,8,16")
    p.add_argument("--out", default="results_hop.json")
    cfg = p.parse_args()
    torch.set_num_threads(1)
    E, V = cfg.E, cfg.E + cfg.hops
    g = torch.Generator().manual_seed(1234)
    Xtr, Ytr, Htr = make_data(cfg.n_train, cfg.chains, E, g, cfg.hops)
    Xva, Yva, Hva = make_data(cfg.n_val, cfg.chains, E, g, cfg.hops)
    if cfg.tf_d == 0:
        target = build("prismu", V, cfg).num_params()
        cfg.tf_d = min(range(32, 513, 8), key=lambda d: abs(TransformerLM(V, d, cfg.layers, heads=cfg.heads)
                                                              .num_params() - target))
    if "gdn" in cfg.models and cfg.gdn_d == 0:
        target = build("prismu", V, cfg).num_params()
        cfg.gdn_d = min(range(32, 1025, 8), key=lambda d: abs(GatedDeltaLM(V, d, cfg.layers, cfg.heads, cfg.d_head)
                                                               .num_params() - target))
    if "mamba" in cfg.models and cfg.mamba_d == 0:
        target = build("prismu", V, cfg).num_params()
        cfg.mamba_d = min(range(32, 1025, 8), key=lambda d: abs(MambaLM(V, d, cfg.layers).num_params() - target))
    res = {"config": vars(cfg), "runs": []}
    for name in cfg.models.split(","):
        torch.manual_seed(cfg.seed)
        model = build(name, V, cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps, pct_start=0.1)
        gen = torch.Generator().manual_seed(cfg.seed)
        t0 = time.time()
        print(f"\n== {name}: params={model.num_params():,}", flush=True)
        for step in range(1, cfg.steps + 1):
            model.train()
            idx = torch.randint(len(Xtr), (cfg.batch_size,), generator=gen)
            loss = F.cross_entropy(logits_of(model, Xtr[idx], E), Ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            if step % (cfg.steps // 8) == 0:
                print(f"  step {step} loss={loss.item():.3f} acc(by hop)={evaluate(model, Xva, Yva, Hva, E)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        run = {"model": name, "params": model.num_params(), "time": round(time.time() - t0, 1),
               "acc": evaluate(model, Xva, Yva, Hva, E)}
        if name.startswith("prismu"):
            run["k_sweep"] = {k: evaluate(model, Xva, Yva, Hva, E, K=int(k)) for k in cfg.k_sweep.split(",")}
            print("  K sweep (acc by hop):", run["k_sweep"], flush=True)
        print(f"{name:12s} params={run['params']:,} acc(by hop)={run['acc']} time={run['time']}s", flush=True)
        res["runs"].append(run)
        json.dump(res, open(cfg.out, "w"), indent=1)


if __name__ == "__main__":
    main()
