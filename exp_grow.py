"""Autonomous parameter growth: PRISM-U adds descent layers by itself when learning stalls.

The model starts small. Every --check steps it compares its smoothed training loss (prediction
error, the perception term it descends) with the previous check; if the relative improvement
falls below --thr and depth is below --max_layers, it calls PRISMU.grow_layer(): a new EnergyLayer
that starts as the identity on the residual stream (function preserved exactly), whose parameters
join the optimizer. Compared at equal steps with fixed-depth models.

  python exp_grow.py --mode grow --start_layers 1 --max_layers 4
  python exp_grow.py --mode fixed --start_layers 4
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F
from exp_lm import build, batches, eval_bpc
from stage20_gpu_scaleup import load_enwik8_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="grow", choices=["grow", "fixed"])
    p.add_argument("--start_layers", type=int, default=1)
    p.add_argument("--max_layers", type=int, default=4)
    p.add_argument("--check", type=int, default=250, help="steps between growth checks")
    p.add_argument("--thr", type=float, default=0.02, help="grow if relative loss improvement < thr")
    p.add_argument("--min_gap", type=int, default=500, help="steps a new layer gets before the next check")
    p.add_argument("--grow_until", type=float, default=0.6,
                   help="no growth after this fraction of training (a new layer needs time to learn)")
    p.add_argument("--layer_warmup", type=int, default=300,
                   help="a grown layer's lr ramps from 0 over this many steps (full lr at once diverges)")
    p.add_argument("--copy_last", action="store_true", help="init a grown layer from the last layer")
    p.add_argument("--split_noise", type=float, default=0.0, help="with --copy_last: perturb copied matrices by noise*std")
    p.add_argument("--no_preserve", action="store_true",
                   help="with --copy_last: full copy incl. output paths (stacking; function not preserved)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--nan_dump", default="", help="save model+batch at the first non-finite step")
    p.add_argument("--layer_kw", default="{}", help="extra EnergyLayer kwargs as JSON, e.g. {\"precond\": true}")
    p.add_argument("--new_lr_mult", type=float, default=1.0, help="lr multiplier for grown layers (catch-up)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_grow.json")
    a = p.parse_args()
    torch.set_num_threads(1)
    cfg = argparse.Namespace(d=128, emb=64, heads=4, d_head=16, dec_hidden=128, solver="picard",
                             write_at="obs", mlp=2.6667, epi=64, direct_read=False, shift_key=True,
                             a_init=0.0, conv=4, layer_kw=a.layer_kw, d_model=128, layers=a.start_layers,
                             K=4, K_lo=1, block=a.block, eval_bs=16)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    tr, va = load_enwik8_split(5_000_000, 50_000)
    train = torch.frombuffer(bytearray(tr), dtype=torch.uint8).long()
    val = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()
    model = build("prismu", cfg)
    model.K_hi_prob = 0.1
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_at(s):     # warmup 5% then cosine, over the whole run (new layers join the same schedule)
        f = s / a.steps
        return a.lr * (f / 0.05 if f < 0.05 else 0.5 * (1 + math.cos(math.pi * (f - 0.05) / 0.95)))

    ema, last, last_grow, events, layer_steps, skipped = None, None, 0, [], 0, 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * (min(1.0, (step - g["born"]) / a.layer_warmup) * a.new_lr_mult if "born" in g else 1.0)
        model.train()
        b = batches(train, a.batch_size, a.block, gen)
        loss = F.cross_entropy(model(b[:, :-1])["logits"].reshape(-1, 256), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):   # non-finite step: skip, keep weights intact
            skipped += 1
            if skipped == 1 and a.nan_dump:
                torch.save({"state": model.state_dict(), "layers": len(model.layers), "batch": b,
                            "rng": gen.get_state()}, a.nan_dump)
            if skipped == 1 or skipped % 100 == 0:
                print(f"  step {step}: non-finite loss/grad (loss={loss.item():.3g} gn={gn.item():.3g}) "
                      f"— skipped ({skipped})", flush=True)
            continue
        opt.step()
        layer_steps += len(model.layers)
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if a.mode == "grow" and step % a.check == 0:
            if (last is not None and step - last_grow >= a.min_gap and step <= a.grow_until * a.steps and len(model.layers) < a.max_layers
                    and (last - ema) / last < a.thr):
                new = model.grow_layer(copy_last=a.copy_last, preserve=not a.no_preserve, split_noise=a.split_noise)
                opt.add_param_group({"params": list(new.parameters()), "lr": 0.0, "born": step})
                last_grow = step
                events.append({"step": step, "layers": len(model.layers), "ema_bpc": ema / math.log(2)})
                print(f"  step {step}: loss stalled ({(last-ema)/last:+.3%}) → grow to {len(model.layers)} layers "
                      f"({model.num_params():,} params)", flush=True)
            last = ema
        if step % 500 == 0:
            print(f"  step {step} layers={len(model.layers)} train_bpc={ema/math.log(2):.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    bpc, _ = eval_bpc(model, val, cfg, torch.device("cpu"), K=1)
    res = dict(vars(a), skipped=skipped, val_bpc_k1=bpc, final_layers=len(model.layers), params=model.num_params(),
               layer_steps=layer_steps, time=time.time() - t0, events=events)
    print(f"{a.mode} start={a.start_layers} final_layers={len(model.layers)} params={model.num_params():,} "
          f"val_bpc(K=1)={bpc:.4f} layer_steps={layer_steps} time={res['time']:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
