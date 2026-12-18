"""GPU scale sweep: PRISM-U vs a parameter-matched Transformer at several sizes.

Each size trains both models on the same enwik8 bytes for the same number of tokens
(tokens_per_param × params), then records val bpc. Run on one CUDA GPU:

    python gpu_scale_sweep.py --sizes 3M,10M,30M,100M --tokens_per_param 20
    python gpu_scale_sweep.py --dry          # print configs and parameter counts only

The Transformer's lr is swept (3 values) at every size so its result is not an
artefact of one untuned lr; PRISM-U uses one lr per size.

Caveat: enwik8 has ~90M training bytes, so at 30M+ params and 20 tokens/param the data
repeats (multiple epochs). A clean >30M comparison needs a larger corpus (e.g. FineWeb-Edu).
"""
import argparse, json, subprocess, sys
from types import SimpleNamespace

# width/depth per size, shared by both models (exp_lm matches the Transformer's width to
# PRISM-U's parameter count); 10M is the CPU-verified config.
SIZES = {
    "3M":   dict(d_model=192, layers=4, d=192, emb=96, dec_hidden=192, heads=6, d_head=32),
    "10M":  dict(d_model=384, layers=4, d=384, emb=192, dec_hidden=384, heads=8, d_head=32),
    "30M":  dict(d_model=512, layers=6, d=512, emb=256, dec_hidden=512, heads=8, d_head=64),
    "100M": dict(d_model=768, layers=10, d=768, emb=384, dec_hidden=768, heads=12, d_head=64),
}
PRISM_LR = {"3M": 3e-3, "10M": 2e-3, "30M": 1.5e-3, "100M": 1e-3}
TF_LRS = {"3M": (1e-3, 2e-3, 4e-3), "10M": (5e-4, 1e-3, 2e-3),
          "30M": (3e-4, 6e-4, 1.2e-3), "100M": (2e-4, 4e-4, 8e-4)}
COMMON = dict(block=1024, batch_size=16, mlp=2.6667, epi=64, K=2, K_lo=1)


def params_of(size):
    sys.argv = ["x"]
    import exp_lm
    cfg = SimpleNamespace(**{**COMMON, **SIZES[size], "conv": 4, "a_init": 0.0, "layer_kw": "{}",
                             "direct_read": False, "shift_key": True, "global_layers": "",
                             "ckpt": False, "grad_sweeps": 0, "solver": "picard",
                             "write_at": "obs", "tf_window": 128})
    try:
        return exp_lm.build("prismu", cfg).num_params()
    except Exception as e:          # build() signature drift: report instead of guessing
        return f"? ({type(e).__name__}: {e})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="3M,10M,30M,100M")
    p.add_argument("--tokens_per_param", type=float, default=20.0)
    p.add_argument("--data_dir", default="", help="enwik8 split dir (default: download)")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    plan = []
    for s in a.sizes.split(","):
        n = params_of(s)
        tokens = a.tokens_per_param * (n if isinstance(n, int) else float(s[:-1]) * 1e6)
        steps = int(tokens / (COMMON["block"] * COMMON["batch_size"]))
        n_train = int(min(9e7, max(2e7, tokens)))       # enwik8 has 90M train bytes
        base = ["python", "exp_lm.py", "--device", "cuda", "--solver", "picard", "--write_at", "obs",
                "--shift_key", "--steps", str(steps), "--n_train", str(n_train), "--n_val", "500000",
                "--eval_bs", "8"]
        for k, v in {**COMMON, **SIZES[s]}.items():
            base += [f"--{k}", str(v)]
        if a.amp:
            base.append("--amp")
        if a.data_dir:
            base += ["--data_dir", a.data_dir]
        runs = [base + ["--models", "prismu", "--lr", str(PRISM_LR[s]), "--out", f"scale_{s}_prismu.json"]]
        runs += [base + ["--models", "transformer", "--lr", str(lr), "--out", f"scale_{s}_tf_{lr:g}.json"]
                 for lr in TF_LRS[s]]
        plan.append((s, n, steps, runs))
    for s, n, steps, runs in plan:
        print(f"== {s}: PRISM-U params={n} steps={steps} ({steps * COMMON['block'] * COMMON['batch_size']/1e6:.0f}M tokens)")
        for r in runs:
            print("   ", " ".join(r))
    if a.dry:
        return
    for s, _, _, runs in plan:
        for r in runs:
            subprocess.run(r, check=True)
    summary = {}
    for s, _, _, runs in plan:
        for r in runs:
            out = r[r.index("--out") + 1]
            with open(out) as f:
                for run in json.load(f)["runs"]:
                    summary.setdefault(s, []).append((out, run["params"], run["val_bpc"], run["train_sec"]))
    for s, rows in summary.items():
        print(f"== {s}")
        for out, n, bpc, sec in rows:
            print(f"   {out:28s} params={n:,} val_bpc={bpc:.4f} time={sec:.0f}s")


if __name__ == "__main__":
    main()
