"""GPU step-time profile: where does a PRISM-U training step go, vs the baselines?

Same 10M config as the equal-time runs (B16, T256, AMP). Prints ms/step (fwd+bwd+AdamW) per model
and, for PRISM-U, the top CUDA kernels so a fused kernel can target the real cost.

  python prof_gpu.py            # on a CUDA machine (Kaggle T4)
"""
import argparse, json, time
import torch
import torch.nn.functional as F

import exp_lm
from prism.train_utils import GraphedTrainer


def cfg_10m(**kw):
    c = dict(d=384, emb=192, heads=8, d_head=32, dec_hidden=384, solver="picard", write_at="obs", mlp=2.6667,
             epi=64, direct_read=False, shift_key=True, a_init=0.0, conv=4, layer_kw="{}", d_model=384,
             layers=4, K=4, K_lo=1, gdn_d=1024, mamba_d=640, tf_d=464)
    c.update(kw)
    return argparse.Namespace(**c)


def step_time(model, graphed: bool, K=None, n=30, B=16, T=256):
    dev = torch.device("cuda")
    model = model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler()
    x = torch.randint(0, 256, (B, T + 1), device=dev)
    if K is not None and hasattr(model, "K_train"):
        model.K_train = (K, K)
    tr = GraphedTrainer(model, (B, T), dev, amp=True) if graphed else None

    def one():
        if tr is not None:
            logits = tr(x[:, :-1].contiguous())
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x[:, :-1], **({"K": K} if K is not None else {}))["logits"]
        loss = F.cross_entropy(logits.float().reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()

    for _ in range(5):
        one()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        one()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000, one


class _Wrap(torch.nn.Module):
    """compiled callable + the original module's parameters / K_train (for step_time)."""
    def __init__(self, cm, m):
        super().__init__()
        self.m = m
        self.cm = [cm]
    def forward(self, x, **kw):
        return self.cm[0](x, **kw)
    @property
    def K_train(self):
        return getattr(self.m, "K_train", None)
    @K_train.setter
    def K_train(self, v):
        if hasattr(self.m, "K_train"):
            self.m.K_train = v


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    out = {}
    cfg = cfg_10m()
    rows = [("prismu K1", lambda: exp_lm.build("prismu", cfg), 1),
            ("prismu K4", lambda: exp_lm.build("prismu", cfg), 4),
            ("transformer", lambda: exp_lm.build("transformer", cfg), None),
            ("gdn", lambda: exp_lm.build("gdn", cfg), None),
            ("mamba", lambda: exp_lm.build("mamba", cfg), None)]
    if "--fast" in __import__("sys").argv:
        rows = rows[:3]
    if "--ablate" in __import__("sys").argv:
        # compiled step time of PRISM-U with one part removed at a time: which part costs what
        abl = [("K0", {}, 0), ("K1", {}, 1), ("K1 epi=0", {"epi": 0}, 1), ("K1 conv=0", {"conv": 0}, 1),
               ("K1 mlp=0", {"mlp": 0.0}, 1), ("K1 no-write", {"layer_kw": '{"write": "none"}'}, 1),
               ("K1 no-readout_v", {"layer_kw": '{"readout_v": false}'}, 1)]
        for name, kw, K in abl:
            try:
                torch._dynamo.reset()
                m = exp_lm.build("prismu", cfg_10m(**kw)).cuda()
                ms, _ = step_time(_Wrap(torch.compile(m), m), False, K)
                print(f"ablate {name:18s}: {ms:7.1f} ms/step  params={sum(p.numel() for p in m.parameters()):,}",
                      flush=True)
            except Exception as e:
                print(f"ablate {name}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()
        return
    fns = {}
    for name, mk, K in rows:
        for graphed in (True, False):
            try:
                m = mk()
                ms, fn = step_time(m, graphed, K)
                out[f"{name} {'graph' if graphed else 'eager'}"] = round(ms, 1)
                print(f"{name:12s} {'graph' if graphed else 'eager'}: {ms:7.1f} ms/step  "
                      f"params={sum(p.numel() for p in m.parameters()):,}", flush=True)
                if not graphed:
                    fns[name] = fn
            except Exception as e:
                print(f"{name} {graphed}: FAILED {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
    # full-model torch.compile (fuses the elementwise ops that dominate PRISM-U's step), both models
    for name, mk, K in (rows[0], rows[1], rows[2]):
        for mode in ("default", "max-autotune-no-cudagraphs"):
            try:
                torch._dynamo.reset()
                m = mk().cuda()
                cm = torch.compile(m, mode=mode)
                ms, _ = step_time(_Wrap(cm, m), False, K)
                out[f"{name} compile-{mode}"] = round(ms, 1)
                print(f"{name:12s} compile[{mode}]: {ms:7.1f} ms/step", flush=True)
            except Exception as e:
                print(f"{name} compile[{mode}]: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()
    from torch.profiler import profile, ProfilerActivity
    for name in ("prismu K1", "transformer"):
        if name not in fns:
            continue
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(5):
                fns[name]()
            torch.cuda.synchronize()
        print(f"\n== top CUDA kernels: {name} (5 steps) ==")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70))
    json.dump(out, open("/kaggle/working/prof.json" if torch.cuda.is_available() else "prof.json", "w"))


if __name__ == "__main__":
    main()
