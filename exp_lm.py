"""
PRISM-U char-level LM on enwik8 — A2 (K on language), C1 (learned write), vs baselines.

Same data, same number of steps, same batch for every model. Reports val bpc,
wall-clock and, for PRISM-U, an inference K sweep and adaptive halting stats.

  python exp_lm.py --smoke
  python exp_lm.py --device cuda --steps 4000
"""

import argparse, copy, gc, json, math, os, time
import torch
import torch.nn.functional as F

from prism.unified import PRISMU
from baselines.seq_models import MambaLM, GatedDeltaLM, TransformerLM, Mamba2LM
from prism.train_utils import GraphedTrainer
from stage20_gpu_scaleup import load_enwik8_split


def build(name, cfg):
    V = 256
    common = dict(d=cfg.d, emb=cfg.emb, heads=cfg.heads, d_head=cfg.d_head,
                  dec_hidden=cfg.dec_hidden, solver=cfg.solver,
                  write_at="obs" if cfg.solver == "picard" else cfg.write_at, mlp_mult=cfg.mlp,
                  epi_window=cfg.epi, direct_read=cfg.direct_read, shift_key=cfg.shift_key,
                  a_init=cfg.a_init, conv=cfg.conv, **json.loads(cfg.layer_kw))
    if name == "prismu_selfwrite":
        return PRISMU(V, cfg.d_model, cfg.layers, K=cfg.K, K_train=(1, cfg.K),
                      **dict(common, write_at="state", solver="seq"))
    if name == "prismu":
        return PRISMU(V, cfg.d_model, cfg.layers, K=cfg.K, K_train=(cfg.K_lo, cfg.K), **common)
    if name == "prismu_k0":
        return PRISMU(V, cfg.d_model, cfg.layers, K=0, K_train=(0, 0), **common)
    if name == "prismu_frozen":
        return PRISMU(V, cfg.d_model, cfg.layers, K=cfg.K, K_train=(1, cfg.K),
                      write="frozen", **common)
    if name == "mamba2":     # Mamba-2 (SSD), fla fused kernel on GPU
        return Mamba2LM(V, cfg.m2_d, cfg.m2_layers or cfg.layers, d_state=cfg.m2_state)
    if name == "gdn":
        return GatedDeltaLM(V, cfg.gdn_d, cfg.layers, cfg.heads, cfg.d_head)
    if name == "gdn_mlp":     # standard Gated DeltaNet block: mixer with H·dh = d_model + SwiGLU
        return GatedDeltaLM(V, cfg.gdnm_d, cfg.layers, max(1, cfg.gdnm_d // cfg.d_head), cfg.d_head,
                            mlp_mult=8 / 3)
    if name == "mamba":
        return MambaLM(V, cfg.mamba_d, cfg.layers)
    if name == "transformer":
        return TransformerLM(V, cfg.tf_d, cfg.layers, heads=cfg.heads)
    if name == "transformer_w":     # sliding-window control
        return TransformerLM(V, cfg.tf_d, cfg.layers, heads=cfg.heads, window=cfg.tf_window)
    raise ValueError(name)


def batches(data, B, T, gen):
    idx = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    return torch.stack([data[i:i + T + 1] for i in idx.tolist()])


@torch.no_grad()
def eval_bpc(model, val, cfg, device, **kw):
    model.eval()
    T = cfg.block
    n = (len(val) - 1) // T
    chunks = val[: n * T + 1]
    xs = torch.stack([chunks[i * T: i * T + T + 1] for i in range(n)])
    tot, cnt, steps = 0.0, 0, []
    i, bs = 0, cfg.eval_bs
    while i < n:
        b = xs[i:i + bs].to(device)
        try:
            out = model(b[:, :-1], **kw)
        except torch.OutOfMemoryError:
            if bs == 1:
                raise
            bs //= 2; torch.cuda.empty_cache()   # shrink the eval chunk and retry
            continue
        i += b.shape[0]
        loss = F.cross_entropy(out["logits"].reshape(-1, 256), b[:, 1:].reshape(-1), reduction="sum")
        tot += loss.item(); cnt += b[:, 1:].numel()
        if "steps" in out:
            steps.append(out["steps"].float().mean().item())
    return tot / cnt / math.log(2), (sum(steps) / len(steps) if steps else None)


def diag_print(model, step, loss, gnorm, toks=None):
    """Training-dynamics trace for divergence hunting: loss, pre-clip grad norm, and every layer's
    unbounded scalars (episodic sharpness β, gain, precisions π, inner step α/L) and weight norms."""
    with torch.no_grad():
        parts = [f"diag {step} loss {loss.item() / math.log(2):.3f} gnorm {float(gnorm):.3g}"]
        for i, l in enumerate(getattr(model, "layers", [])):
            if not hasattr(l, "_params"):
                continue
            P = l._params()
            t = [f"pi1 {P['pi1'].max().item():.3g}", f"pi3 {P['pi3'].max().item():.3g}",
                 f"a {P['alpha'].float().mean().item():.3g}"]
            if P.get("pi2") is not None:
                t.append(f"pi2 {P['pi2'].max().item():.3g}")
            if getattr(l, "epi_window", 0):
                t += [f"beta {l.log_beta.exp().max().item():.3g}", f"gain {l.epi_gain.abs().max().item():.3g}"]
            if getattr(l, "precond", False):
                t.append(f"L {l._majorizer(P).item():.3g}")
            t += [f"|W1| {l.W1.weight.norm().item():.3g}", f"|W2| {l.W2.weight.norm().item():.3g}",
                  f"|Wv| {l.Wv.weight.norm().item():.3g}" if hasattr(l, "Wv") else ""]
            parts.append(f"L{i}[" + " ".join(x for x in t if x) + "]")
        print("  " + " ".join(parts), flush=True)
        if toks is not None and hasattr(model, "layers"):    # activations: per-layer output and logits, K=1 vs K=4
            for K in (1, 4):
                acts, xs = [], []
                def hook(m, i, o):
                    acts.append(o[0] if isinstance(o, tuple) else o)
                    st = o[1] if isinstance(o, tuple) and len(o) > 1 else None
                    if isinstance(st, (tuple, list)) and torch.is_tensor(st[0]):
                        xs.append(st[0])
                hooks = [l.register_forward_hook(hook) for l in model.layers]
                was = model.training
                model.eval()
                try:
                    lg = model(toks, K=K)["logits"]
                finally:
                    model.train(was)
                    for h in hooks:
                        h.remove()
                print(f"    acts K={K}: logits max {lg.abs().max().item():.3g} | layer out rms "
                      + " ".join(f"{a.float().pow(2).mean().sqrt().item():.3g}" for a in acts)
                      + " | last x rms " + " ".join(f"{x.float().pow(2).mean().sqrt().item():.3g}" for x in xs),
                      flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", default="prismu,gdn,mamba,prismu_k0,prismu_frozen")
    p.add_argument("--n_train", type=int, default=5_000_000)
    p.add_argument("--n_val", type=int, default=200_000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--emb", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d_head", type=int, default=32)
    p.add_argument("--dec_hidden", type=int, default=256)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--K_lo", type=int, default=1)
    p.add_argument("--K_hi_prob", type=float, default=-1,
                   help="PRISM-U: train with K=--K at this probability, else K_lo (default: uniform K_lo..K)")
    p.add_argument("--K_switch", type=float, default=-1,
                   help="PRISM-U: after this fraction of training, switch from --K_hi_prob to uniform K_lo..K "
                        "(late thinking curriculum; -1 = off)")
    p.add_argument("--deep_sup", type=float, default=-1,
                   help="PRISM-U: on K=--K steps also train K_lo in the same batch; loss = mean of both + this weight × "
                        "relu(CE_K − CE_Klo) so deeper descent is pushed to be no worse (−1 = off)")
    p.add_argument("--mlp", type=float, default=0.0, help="PRISM-U SwiGLU readout MLP width multiple (0 = none)")
    p.add_argument("--epi", type=int, default=0, help="PRISM-U episodic Hopfield window W (0 = none)")
    p.add_argument("--direct_read", action="store_true", help="ablation: retrieval straight to readout")
    p.add_argument("--tf_window", type=int, default=128)
    p.add_argument("--shift_key", action="store_true", help="memory stores (k_{t-1} -> v_t)")
    p.add_argument("--global_layers", default="", help="layers whose episodic memory is global (needs --epi)")
    p.add_argument("--ckpt", action="store_true", help="PRISM-U: recompute descent sweeps in backward (less memory)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time_budget", type=float, default=0,
                   help="train for this many seconds of training time (eval excluded) instead of --steps; "
                        "the one-cycle lr schedule follows elapsed time")
    p.add_argument("--layer_kw", default="{}", help="extra EnergyLayer kwargs as JSON")
    p.add_argument("--a_init", type=float, default=0.0, help="PRISM-U prior decay bias (sigmoid)")
    p.add_argument("--conv", type=int, default=4, help="PRISM-U sensory conv width")
    p.add_argument("--grad_sweeps", type=int, default=0)
    p.add_argument("--conf_aux", type=float, default=1.0, help="weight of each layer's own next-token CE "
                   "(trains the predictor inside E when layer_kw conf_beta > 0)")
    p.add_argument("--init", default="", help="load model weights only (fine-tune: fresh optimizer/schedule)")
    p.add_argument("--amp", action="store_true", help="fp16 autocast + GradScaler (CUDA)")
    p.add_argument("--gdn_d", type=int, default=0)
    p.add_argument("--m2_d", type=int, default=256)
    p.add_argument("--m2_layers", type=int, default=0)
    p.add_argument("--m2_state", type=int, default=64)
    p.add_argument("--gdnm_d", type=int, default=0)
    p.add_argument("--mamba_d", type=int, default=0)
    p.add_argument("--tf_d", type=int, default=0)
    p.add_argument("--k_sweep", default="0,1,2,4,8")
    p.add_argument("--data_dir", default="")
    p.add_argument("--solver", default="seq", choices=["seq", "picard"])
    p.add_argument("--write_at", default="evidence")
    p.add_argument("--out", default="results_lm.json")
    p.add_argument("--resume", default="", help="checkpoint prefix: save at every eval, resume if present "
                   "(survives container restarts)")
    p.add_argument("--no_graph", action="store_true")
    p.add_argument("--guard", type=int, default=500,
                   help="snapshot every N steps; restore + halve lr on divergence (0 = off)")
    p.add_argument("--diag", type=int, default=0, help="print training-dynamics diagnostics every N steps")
    p.add_argument("--inject_nan", type=int, default=0, help="debug: corrupt one weight at this step")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the training forward (all models alike; CPU inductor fuses elementwise ops)")
    p.add_argument("--smoke", action="store_true")
    cfg = p.parse_args()
    if cfg.smoke:
        cfg.n_train, cfg.n_val, cfg.steps, cfg.block, cfg.batch_size = 200_000, 20_000, 5, 32, 8
        cfg.d_model, cfg.d, cfg.emb, cfg.dec_hidden, cfg.layers = 64, 64, 32, 64, 1
    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "cpu"
    device = torch.device(cfg.device)

    if cfg.data_dir:
        with open(f"{cfg.data_dir}/enwik8-train.txt", "rb") as f:
            tr = f.read(cfg.n_train)
        with open(f"{cfg.data_dir}/enwik8-valid.txt", "rb") as f:
            va = f.read(cfg.n_val)
    else:
        tr, va = load_enwik8_split(cfg.n_train, cfg.n_val)
    train = torch.frombuffer(bytearray(tr), dtype=torch.uint8).long()
    val = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()

    target = build("prismu", cfg).num_params()
    for key, cls in (("gdn_d", lambda d: GatedDeltaLM(256, d, cfg.layers, cfg.heads, cfg.d_head)),
                     ("gdnm_d", lambda d: GatedDeltaLM(256, d, cfg.layers, max(1, d // cfg.d_head), cfg.d_head,
                                                       mlp_mult=8 / 3)),
                     ("mamba_d", lambda d: MambaLM(256, d, cfg.layers)),
                     ("tf_d", lambda d: TransformerLM(256, d, cfg.layers, heads=cfg.heads))):
        if getattr(cfg, key) == 0:
            setattr(cfg, key, min(range(32, 1025, 8), key=lambda d: abs(cls(d).num_params() - target)))

    results = {"config": vars(cfg), "runs": []}
    for name in cfg.models.split(","):
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        model = build(name, cfg).to(device)
        for i in (int(j) for j in cfg.global_layers.split(",") if j != ""):
            model.layers[i].epi_window = -1      # hybrid: this layer's episodic buffer spans the whole context
        for l in getattr(model, "layers", []):
            if hasattr(l, "grad_sweeps"):
                l.grad_sweeps = cfg.grad_sweeps
            if hasattr(l, "ckpt_sweeps"):
                l.ckpt_sweeps = cfg.ckpt
        if cfg.K_hi_prob >= 0 and hasattr(model, "K_hi_prob"):
            model.K_hi_prob = cfg.K_hi_prob
        model.train()
        trainer = (GraphedTrainer(model, (cfg.batch_size, cfg.block), device, amp=cfg.amp)
                   if device.type == "cuda" and not cfg.no_graph else None)
        if trainer is not None:     # capture/autotune before the clock starts (same for every model)
            tw = time.time(); trainer.warm()
            print(f"  graphs captured in {time.time()-tw:.0f}s (not charged to the budget)", flush=True)
        fwd = None
        if cfg.compile and trainer is None:
            # K is drawn outside the compiled region (same RNG stream as model.forward), one graph per K.
            # The CPU scan recurses over chunk ends (a few shapes per K): allow those variants.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            fwd = torch.compile(lambda x, kw: model(x, **kw)["logits"])
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01, betas=(0.9, 0.95))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps, pct_start=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
        st = model.state_floats() if hasattr(model, "state_floats") else None
        print(f"\n== {name}: params={model.num_params():,} state={st}", flush=True)
        t0, curve = time.time(), []
        budget, t_train, next_eval = cfg.time_budget, 0.0, 0.1
        # divergence guard: keep an in-memory snapshot of the last healthy state; on a run of non-finite
        # losses or non-finite weights/buffers, restore it and halve the lr (in-place: CUDA graphs stay valid)
        lr_mult, bad, snap, n_restore = 1.0, 0, None, 0
        start, ck = 1, (f"{cfg.resume}_{name}.ckpt" if cfg.resume else "")
        if cfg.init and not (ck and os.path.exists(ck)):
            c = torch.load(cfg.init, map_location=device, weights_only=False)
            miss = model.load_state_dict(c["model"] if "model" in c else c, strict=False)
            print(f"  init weights from {cfg.init} (new params: {miss.missing_keys})", flush=True)
        if ck and os.path.exists(ck):
            c = torch.load(ck, map_location=device, weights_only=False)
            model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
            scaler.load_state_dict(c["scaler"]); gen.set_state(c["gen"]); torch.set_rng_state(c["rng"])
            start, curve, t_train, next_eval = c["step"] + 1, c["curve"], c["t_train"], c["next_eval"]
            t0 -= c["elapsed"]
            print(f"  resumed from {ck} at step {c['step']}", flush=True)
        for step in range(start, (cfg.steps if budget <= 0 else 10**9) + 1):
            if budget > 0:     # equal wall-clock: lr follows the elapsed fraction of the budget
                frac = min(t_train / budget, 1.0)
                if frac < 0.05:
                    lr = cfg.lr / 25 + (cfg.lr - cfg.lr / 25) * frac / 0.05
                else:
                    c = (frac - 0.05) / 0.95
                    lr = cfg.lr / 25e4 + (cfg.lr - cfg.lr / 25e4) * 0.5 * (1 + math.cos(math.pi * c))
                for g in opt.param_groups:
                    g["lr"] = lr * lr_mult
            ts = time.time()
            model.train()
            b = batches(train, cfg.batch_size, cfg.block, gen).to(device)
            if trainer:
                logits = trainer(b[:, :-1].contiguous())
            else:
                base = fwd if fwd is not None else (lambda x, kw: model(x, **kw)["logits"])
                if cfg.amp and device.type == "cuda":     # eager/compiled path: autocast like the graph path
                    def run(x, kw, base=base):
                        with torch.autocast("cuda", dtype=torch.float16):
                            return base(x, kw).float()
                else:
                    run = base
                if cfg.K_switch >= 0 and hasattr(model, "K_hi_prob") and model.K_hi_prob is not None:
                    prog = min(t_train / budget, 1.0) if budget > 0 else step / cfg.steps
                    if prog >= cfg.K_switch:     # late curriculum: from here on sample K uniformly
                        model.K_hi_prob = None
                        print(f"  K_switch: uniform K {model.K_train} from step {step}", flush=True)
                Ks = model.sample_K() if hasattr(model, "sample_K") else None
                logits = run(b[:, :-1], {"K": Ks} if Ks is not None else {})
            loss = F.cross_entropy(logits.reshape(-1, 256), b[:, 1:].reshape(-1))
            for l in getattr(model, "layers", []):     # predictive term: each layer's own predictor
                if getattr(l, "conf", False) and l._conf_X is not None:
                    lc = l.W_c(l._conf_X.float()).reshape(-1, 256)
                    loss = loss + cfg.conf_aux * F.cross_entropy(lc, b[:, 1:].reshape(-1)) / len(model.layers)
                    l._conf_X = None
            if (cfg.deep_sup >= 0 and not trainer and Ks is not None
                    and Ks > model.K_train[0]):     # deep step: also supervise the shallow descent
                lo = F.cross_entropy(run(b[:, :-1], {"K": model.K_train[0]}).reshape(-1, 256),
                                     b[:, 1:].reshape(-1))
                loss = 0.5 * (loss + lo) + cfg.deep_sup * F.relu(loss - lo.detach())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if cfg.diag and step % cfg.diag == 0:
                diag_print(model, step, loss, gnorm, b[:2, :-1])
            scaler.step(opt); scaler.update()
            if budget <= 0:
                sch.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train += time.time() - ts
            if cfg.inject_nan and step == cfg.inject_nan:
                with torch.no_grad():
                    next(model.parameters()).fill_(float("nan"))
            if cfg.guard:
                bad = 0 if torch.isfinite(loss.detach()) else bad + 1
                if step % cfg.guard == 0 or bad >= 20:
                    healthy = bad < 20 and all(torch.isfinite(t).all() for t in model.state_dict().values()
                                               if t.is_floating_point())
                    if healthy and bad == 0:
                        snap = ({k: v.detach().clone() for k, v in model.state_dict().items()},
                                copy.deepcopy(opt.state_dict()))
                    if not healthy:     # root-cause data: which tensors broke, and the inner-step sizes
                        badt = [k for k, v in model.state_dict().items()
                                if v.is_floating_point() and not torch.isfinite(v).all()]
                        print(f"  guard: step {step} bad_losses={bad} non-finite tensors={badt[:8]}"
                              f"{' ...' if len(badt) > 8 else ''}", flush=True)
                        for i, l in enumerate(getattr(model, "layers", [])):
                            if hasattr(l, "_params") and getattr(l, "precond", False):
                                with torch.no_grad():
                                    P = l._params()
                                    print(f"    layer {i}: alpha mean {P['alpha'].float().mean().item():.4g}"
                                          f" L {l._majorizer(P).item():.4g}", flush=True)
                    if not healthy and snap is not None:
                        with torch.no_grad():
                            for k, v in model.state_dict().items():
                                v.copy_(snap[0][k])
                        opt.load_state_dict(snap[1])
                        lr_mult *= 0.5; bad = 0; n_restore += 1
                        print(f"  guard: non-finite at step {step} -> restored last snapshot, lr x{lr_mult:g}",
                              flush=True)
            done = budget > 0 and t_train >= budget
            if (budget <= 0 and (step % max(1, cfg.steps // 10) == 0 or step == cfg.steps)) or \
               (budget > 0 and (t_train >= next_eval * budget or done)):
                next_eval += 0.1
                bpc, _ = eval_bpc(model, val, cfg, device)
                curve.append((step, round(bpc, 4)))
                print(f"  step {step:5d} train_bpc={loss.item()/math.log(2):.3f} "
                      f"val_bpc={bpc:.4f} ({time.time()-t0:.0f}s, train {t_train:.0f}s)", flush=True)
                if ck:
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                                "scaler": scaler.state_dict(), "gen": gen.get_state(),
                                "rng": torch.get_rng_state(), "step": step, "curve": curve,
                                "t_train": t_train, "next_eval": next_eval,
                                "elapsed": time.time() - t0}, ck + ".tmp")
                    os.replace(ck + ".tmp", ck)
            if done:
                break
        run = {"model": name, "params": model.num_params(), "state_floats": st,
               "val_bpc": curve[-1][1], "curve": curve, "train_sec": round(time.time() - t0, 1),
               "train_only_sec": round(t_train, 1), "steps_done": step, "guard_restores": n_restore}
        if name in ("prismu", "prismu_frozen", "prismu_selfwrite"):
            run["k_sweep"] = {k: round(eval_bpc(model, val, cfg, device, K=int(k))[0], 4)
                              for k in cfg.k_sweep.split(",")}
            run["halting"] = {}
            for tol in (0.1, 0.03):
                bpc, stp = eval_bpc(model, val, cfg, device, K=2 * cfg.K, halt_tol=tol)
                run["halting"][str(tol)] = {"bpc": round(bpc, 4), "mean_steps": round(stp, 2)}
            print("  K sweep:", run["k_sweep"], "halting:", run["halting"], flush=True)
        results["runs"].append(run)
        with open(cfg.out, "w") as f:
            json.dump(results, f, indent=1)
        if device.type == "cuda":
            torch.save(model.state_dict(), f"{name}_lm.pt")
            # release this model's CUDA-graph memory pools before the next model
            del trainer, opt, sch, model
            gc.collect(); torch.cuda.empty_cache()

    print("\n== summary ==")
    for r in results["runs"]:
        print(f"{r['model']:14s} params={r['params']:,} val_bpc={r['val_bpc']:.4f} "
              f"time={r['train_sec']}s {r.get('k_sweep', '')}")


if __name__ == "__main__":
    main()
