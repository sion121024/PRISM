"""Autonomous growth when the task demand rises: associative-recall curriculum (pairs 8 → 16 → 24 → 32).

Growth makes sense when the needed capacity is not known in advance. The model starts with one
EnergyLayer; at the end of each curriculum phase, if validation recall on that phase is below --acc_thr,
it grows a layer (PRISMU.grow_layer, copy of the last layer, function-preserving) before the next phase.
Compared with fixed 1-layer and fixed max-layer models on the same curriculum: final recall on every
difficulty, and layer-epochs (training compute).

  python exp_grow_recall.py --mode grow
  python exp_grow_recall.py --mode fixed --layers 4
"""
import argparse, json, time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from prism.unified import PRISMU
from tasks import AssocRecallDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="grow", choices=["grow", "fixed"])
    p.add_argument("--layers", type=int, default=1, help="start (grow) or fixed depth")
    p.add_argument("--max_layers", type=int, default=4)
    p.add_argument("--acc_thr", type=float, default=0.9)
    p.add_argument("--phases", default="8,16,24,32")
    p.add_argument("--epochs", type=int, default=6, help="epochs per phase")
    p.add_argument("--n_train", type=int, default=8000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--vocab", type=int, default=32, help="key and value vocab size (pairs <= vocab)")
    p.add_argument("--zero_res", type=int, default=-1, help="zero-init residual paths of layers[i:] (-1 = off)")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--axis", default="layers", choices=["layers", "heads"], help="what grows: depth or memory width")
    p.add_argument("--head_step", type=int, default=2)
    p.add_argument("--max_heads", type=int, default=8)
    p.add_argument("--head_init", default="zero", choices=["zero", "quiet", "split"])
    p.add_argument("--split_noise", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_grow_recall.json")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    KV, VV = a.vocab, a.vocab
    phases = [int(x) for x in a.phases.split(",")]
    model = PRISMU(KV + VV + 1, 96, a.layers, K=4, K_train=(1, 4), d=128, emb=64, heads=a.heads, d_head=16,
                   dec_hidden=96, solver="picard", write_at="obs", epi_window=0, shift_key=True)
    if a.zero_res >= 0:
        model.zero_init_residual(a.zero_res)

    def loaders(n_pairs, seed):
        tr = AssocRecallDataset(a.n_train, n_pairs, KV, VV, seed=seed)
        va = AssocRecallDataset(1000, n_pairs, KV, VV, seed=seed + 999)
        return DataLoader(tr, 128, shuffle=True), DataLoader(va, 256)

    def acc(loader):
        model.eval()
        c = n = 0
        with torch.no_grad():
            for tok, lab in loader:
                lg = model(tok)["logits"][:, -1, KV:KV + VV]
                c += (lg.argmax(-1) == lab).sum().item()
                n += lab.numel()
        return c / n

    layer_epochs, head_epochs, log, t0 = 0, 0, [], time.time()
    vals = {}
    for pi, n_pairs in enumerate(phases):
        tr, va = loaders(n_pairs, a.seed * 100 + pi)
        vals[n_pairs] = va
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr), pct_start=0.1)
        for ep in range(a.epochs):
            model.train()
            for tok, lab in tr:
                lg = model(tok)["logits"][:, -1, KV:KV + VV]
                loss = F.cross_entropy(lg, lab)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step(); sch.step()
            layer_epochs += len(model.layers)
            head_epochs += sum(l.H for l in model.layers)
        r = acc(va)
        log.append({"phase_pairs": n_pairs, "layers": len(model.layers), "heads": model.layers[0].H, "acc": r})
        print(f"  phase pairs={n_pairs} layers={len(model.layers)} heads={model.layers[0].H} acc={r:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if a.mode == "grow" and r < a.acc_thr and pi + 1 < len(phases):
            if a.axis == "layers" and len(model.layers) < a.max_layers:
                model.grow_layer(copy_last=True)
                print(f"  → recall {r:.3f} < {a.acc_thr}: grow to {len(model.layers)} layers", flush=True)
            elif a.axis == "heads" and model.layers[0].H < a.max_heads:
                model.grow_heads(min(a.head_step, a.max_heads - model.layers[0].H), init=a.head_init, split_noise=a.split_noise)
                print(f"  → recall {r:.3f} < {a.acc_thr}: grow to {model.layers[0].H} memory heads "
                      f"({model.num_params():,} params)", flush=True)
    final = {n: acc(v) for n, v in vals.items()}
    res = dict(vars(a), final=final, log=log, final_layers=len(model.layers), params=model.num_params(),
               layer_epochs=layer_epochs, head_epochs=head_epochs, final_heads=model.layers[0].H, time=time.time() - t0)
    print(f"{a.mode} layers={len(model.layers)} heads={model.layers[0].H} head_epochs={head_epochs} params={model.num_params():,} layer_epochs={layer_epochs} final="
          + " ".join(f"{k}:{v:.3f}" for k, v in final.items()), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
