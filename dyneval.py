"""Test-time learning (dynamic evaluation) on a trained LM checkpoint.

PRISM's thesis is that perception, memory and learning are all descent. Fast weights already
descend within a block; dynamic evaluation lets the slow weights also descend on text the model
has just read: score a block, then take one gradient step on that block before the next one.
Applied identically to every model, so the comparison stays fair.

  python dyneval.py RUN_DIR [--lr 1e-4] [--n_val 100000] [--K 1]

RUN_DIR holds results_lm.json (its config builds the model) and <name>_lm.pt.
"""
import argparse, json, math, os, time, types
import torch
import torch.nn.functional as F
from exp_lm import build
from stage20_gpu_scaleup import load_enwik8_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--opt", default="sgd", choices=["sgd", "rms"])
    p.add_argument("--n_val", type=int, default=100_000)
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--block", type=int, default=0, help="eval block length (0 = training block)")
    p.add_argument("--attn_window", type=int, default=0,
                   help="Transformer: impose a sliding attention window at eval (keeps attention distances "
                        "inside the trained range when --block exceeds it)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cfg = types.SimpleNamespace(**json.load(open(f"{a.run_dir}/results_lm.json"))["config"])
    name = cfg.models.split(",")[0]
    model = build(name, cfg)
    model.load_state_dict(torch.load(f"{a.run_dir}/{name}_lm.pt", map_location="cpu", weights_only=True))
    if a.attn_window and hasattr(model, "blocks"):
        for blk in model.blocks:
            blk.window = a.attn_window
    _, va = load_enwik8_split(cfg.n_train, a.n_val)     # same val region as training run
    val = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()
    T = a.block or cfg.block
    n = (len(val) - 1) // T
    kw = {"K": a.K} if name.startswith("prismu") else {}
    params = [q for q in model.parameters() if q.requires_grad]
    if a.opt == "rms":     # per-parameter step scale from the gradient's running RMS (Krause et al. style)
        ms = [torch.zeros_like(q) for q in params]
    tot, cnt, t0 = 0.0, 0, time.time()
    model.eval()     # no dropout; the update still uses gradients
    for i in range(n):
        b = val[i * T: i * T + T + 1].unsqueeze(0)
        logits = model(b[:, :-1], **kw)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, 256), b[:, 1:].reshape(-1))
        tot += loss.item() * T; cnt += T          # scored before the model learns from this block
        if a.lr > 0:
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for j, q in enumerate(params):
                    if q.grad is None:
                        continue
                    if a.opt == "rms":
                        ms[j].mul_(0.99).addcmul_(q.grad, q.grad, value=0.01)
                        q.add_(q.grad / (ms[j].sqrt() + 1e-8), alpha=-a.lr)
                    else:
                        q.add_(q.grad, alpha=-a.lr)
        if (i + 1) % 50 == 0:
            print(f"  block {i+1}/{n} bpc={tot/cnt/math.log(2):.4f} ({time.time()-t0:.0f}s)", flush=True)
    bpc = tot / cnt / math.log(2)
    print(f"{name} {a.run_dir} block={T} lr={a.lr} opt={a.opt} K={a.K} bpc={bpc:.4f} time={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
