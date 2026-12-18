"""
Long-context axis: where a fixed-size state should matter.

(1) Needle recall in noise: n_pairs key→value pairs scattered at random positions in a
    stream of L noise tokens, then [SEP, query key] → value. Trained at --L_train,
    evaluated at longer L (length extrapolation, no retraining).
(2) Cost vs length: one training step (time, peak memory) at fixed tokens/batch for
    L in --cost_L, every model under the same CUDA-graph trainer.

  python exp_long.py --device cuda --models prismu,gdn,transformer
"""

import json, time, gc
import torch
import torch.nn.functional as F

from exp_recall import make_parser, match_dims, build, evaluate, train
from prism.train_utils import GraphedTrainer
import prism.unified as U


class NoisyRecall(torch.utils.data.Dataset):
    """vocab: keys [0,kv) · values [kv, kv+vv) · SEP · noise [SEP+1, SEP+1+noise).

    The stream ends with [SEP, q_1 … q_m]: m distinct stored keys are queried (dense
    supervision, as in MQAR); the label of q_i is read at q_i's own position.
    """

    def __init__(self, n, L, n_pairs, kv, vv, noise, seed, n_query=1):
        g = torch.Generator().manual_seed(seed)
        sep = kv + vv
        seq = sep + 1 + torch.randint(0, noise, (n, L), generator=g)
        keys = torch.argsort(torch.rand(n, kv, generator=g), 1)[:, :n_pairs]
        vals = torch.randint(0, vv, (n, n_pairs), generator=g)
        # non-overlapping pair slots: pick n_pairs distinct slots of width 2 in [0, L-2)
        m = n_query
        slots = torch.argsort(torch.rand(n, (L - 1 - m) // 2, generator=g), 1)[:, :n_pairs] * 2
        rows = torch.arange(n).unsqueeze(1)
        seq[rows, slots] = keys
        seq[rows, slots + 1] = kv + vals
        q = torch.argsort(torch.rand(n, n_pairs, generator=g), 1)[:, :m]
        seq[:, -1 - m] = sep
        seq[:, L - m:] = keys.gather(1, q)
        y = vals.gather(1, q)
        self.x, self.y = seq, (y[:, 0] if m == 1 else y)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def loader(self, bs, shuffle):
        return torch.utils.data.DataLoader(self, bs, shuffle=shuffle, drop_last=shuffle)


def step_cost(model, B, L, device, iters=5):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tr = GraphedTrainer(model, (B, L), device)
    x = torch.randint(0, 64, (B, L), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ts = []
    warm = 12   # every K in K_train gets graphed (and compiled) before timing
    for i in range(iters + warm):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        loss = tr(x)[:, -1].float().logsumexp(-1).mean()
        opt.zero_grad(set_to_none=False); loss.backward(); opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warm:
            ts.append(time.time() - t)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return sum(ts) / len(ts), mem


def main():
    p = make_parser()
    p.add_argument("--L_train", type=int, default=256)
    p.add_argument("--L_eval", default="256,1024,4096")
    p.add_argument("--n_pairs_long", type=int, default=8)
    p.add_argument("--noise", type=int, default=64)
    p.add_argument("--n_query", type=int, default=0, help="queries per stream (0 = n_pairs_long)")
    p.add_argument("--n_eval_long", type=int, default=1000,
                   help="eval streams at L >= 16384 (O(L^2) attention on CPU is slow; 1000 elsewhere)")
    p.add_argument("--cost_L", default="512,2048,8192")
    p.add_argument("--cost_tokens", type=int, default=32768, help="B·L per cost step")
    p.add_argument("--skip_cost", action="store_true")
    p.add_argument("--mem_chunks", default="32", help="PRISM-U delta-rule chunk sizes to cost (comma list)")
    cfg = p.parse_args()
    if cfg.smoke:
        cfg.n_train, cfg.n_val, cfg.epochs, cfg.batch_size = 256, 64, 1, 32
        cfg.L_train, cfg.L_eval, cfg.cost_L, cfg.cost_tokens = 32, "32,64", "32,64", 256
        cfg.n_pairs_long, cfg.noise = 2, 8
    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "cpu"
    device = torch.device(cfg.device)
    vocab = cfg.key_vocab + cfg.val_vocab + 1 + cfg.noise
    match_dims(cfg, vocab)
    models = cfg.models.split(",")
    results = {"config": vars(cfg), "recall": [], "cost": []}

    def dump():
        with open(cfg.out, "w") as f:
            json.dump(results, f, indent=1)

    # ---- (1) needle recall in noise, length extrapolation ---- #
    nq = cfg.n_query or cfg.n_pairs_long
    kw = (cfg.n_pairs_long, cfg.key_vocab, cfg.val_vocab, cfg.noise)
    for seed in range(cfg.seed0, cfg.seed0 + cfg.seeds):
        tr = NoisyRecall(cfg.n_train, cfg.L_train, *kw, seed=1000 + seed, n_query=nq).loader(cfg.batch_size, True)
        va = NoisyRecall(cfg.n_val, cfg.L_train, *kw, seed=99, n_query=nq).loader(cfg.batch_size, False)
        for m in models:
            torch.manual_seed(seed)
            model = build(m, vocab, cfg)
            best, curve, sec, model = train(model, m, tr, va, cfg, device)
            run = {"model": m, "seed": seed, "params": model.num_params(), "best_acc": best,
                   "curve": curve, "sec": round(sec, 1), "by_L": {}}
            for L in [int(x) for x in cfg.L_eval.split(",")]:
                bs = max(1, min(cfg.batch_size, 65536 // L))
                ev = NoisyRecall(1000 if L < 16384 else cfg.n_eval_long, L, *kw, seed=77,
                                 n_query=nq).loader(bs, False)
                try:
                    run["by_L"][L] = round(evaluate(model, m, ev, cfg, device)[0], 4)
                except torch.OutOfMemoryError:
                    run["by_L"][L] = "OOM"
                    torch.cuda.empty_cache()
            results["recall"].append(run)
            print(json.dumps({k: v for k, v in run.items() if k != "curve"}), flush=True)
            dump()
            del model; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---- (2) cost vs length at fixed tokens per step ---- #
    if not cfg.skip_cost:
        for L in [int(x) for x in cfg.cost_L.split(",")]:
            B = max(1, cfg.cost_tokens // L)
            runs = [(m, c) for m in models
                    for c in ([int(x) for x in cfg.mem_chunks.split(",")] if m.startswith("prismu") else [None])]
            for m, c in runs:
                torch.manual_seed(0)
                model = build(m, vocab, cfg)
                if c is not None:
                    U.MEM_CHUNK = c
                try:
                    sec, mem = step_cost(model, B, L, device)
                    row = {"model": m if c is None else f"{m}-C{c}", "L": L, "B": B, "ms_step": round(sec * 1000, 1),
                           "tok_s": round(B * L / sec), "peak_MiB": mem and round(mem)}
                except torch.OutOfMemoryError:
                    row = {"model": m, "L": L, "B": B, "ms_step": "OOM"}
                results["cost"].append(row)
                print(json.dumps(row), flush=True)
                dump()
                del model; gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
