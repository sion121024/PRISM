"""Per-token inference cost vs context length: PRISM-U (fixed-size state) vs Transformer (KV cache).

PRISM-U's outer clock keeps a fixed state (x, S, and the W-slot episodic buffer), so one
generated token costs the same at any context length. A Transformer must keep and attend
over its whole KV cache. FLOPs per token are measured with FlopCounterMode on a forward
pass (PRISM: total/T; Transformer: linear part from a forward, plus 4·L·d·T attention for
decoding at position T). Memory = the state carried between tokens (fp32).

    python bench_inference_cost.py
"""
import argparse, json
import torch
from torch.utils.flop_counter import FlopCounterMode
from exp_lm import build


def flops(m, T):
    x = torch.randint(0, 256, (1, T))
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epi", type=int, default=128)
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--size", default="small", choices=["small", "36m"])
    a = p.parse_args()
    cfg = argparse.Namespace(d=128, emb=64, heads=4, d_head=16, dec_hidden=128, solver="picard",
                             write_at="obs", mlp=2.6667, epi=a.epi, direct_read=False, shift_key=True,
                             a_init=0.0, conv=4, d_model=128, layers=3, K=a.K, K_lo=a.K, gdn_d=0,
                             mamba_d=0, tf_d=152, layer_kw="{}")
    if a.size == "36m":   # the 36M GPU configs (kaggle_queue.sh entries 4-7)
        cfg.__dict__.update(d=384, emb=192, heads=12, d_head=32, dec_hidden=576, d_model=640,
                            layers=6, tf_d=704, layer_kw='{"precond": "cap"}')
    pm = build("prismu", cfg).eval()
    tm = build("transformer", argparse.Namespace(**{**vars(cfg), "heads": 8 if a.size == "36m" else cfg.heads})).eval()
    L, d, H, dh = cfg.layers, cfg.tf_d, cfg.heads, cfg.d_head
    # PRISM per-token FLOPs (window attention included; constant in context length)
    T0 = 4 * a.epi
    pf = flops(pm, T0) / T0
    # Transformer: linear per-token part (T=1 has no attention cost to speak of)
    tf_lin = flops(tm, 1)
    # carried state (floats): PRISM x per layer + S (H·dh·dh) + episodic (W keys+values) + conv taps
    p_state = L * (cfg.d + H * dh * dh + a.epi * 2 * H * dh + (cfg.conv - 1) * cfg.d_model)
    rows = []
    for T in (256, 1024, 4096, 16384, 65536, 262144, 1048576):
        tf_f = tf_lin + 4 * L * d * T
        kv = 2 * L * d * T
        rows.append(dict(T=T, prism_flops=pf, tf_flops=tf_f, flop_ratio=tf_f / pf,
                         prism_state_kb=p_state * 4 / 1024, tf_kv_kb=kv * 4 / 1024, mem_ratio=kv / p_state))
    print(f"params: PRISM-U {pm.num_params():,}  Transformer {tm.num_params():,}")
    print(f"{'context':>9} | {'PRISM MFLOP/tok':>15} {'TF MFLOP/tok':>12} {'compute×':>9} | "
          f"{'PRISM state':>11} {'TF KV cache':>12} {'memory×':>8}")
    for r in rows:
        print(f"{r['T']:>9,} | {r['prism_flops']/1e6:>15.2f} {r['tf_flops']/1e6:>12.2f} {r['flop_ratio']:>8.1f}× | "
              f"{r['prism_state_kb']:>8.0f} KB {r['tf_kv_kb']/1024:>9.1f} MB {r['mem_ratio']:>7.0f}×")
    out = "results_inference_cost.json" if a.size == "small" else f"results_inference_cost_{a.size}.json"
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
