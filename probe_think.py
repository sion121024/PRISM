"""Does extra inner-clock descent help if later sweeps re-weight E's terms?

Loads a trained PRISM-U checkpoint and evaluates val bpc for K sweeps where sweeps
after the first use precisions (s1·Π1, s2·Π2, s3·Π3). Hypothesis: the fixed point is a
worse predictor because the perception term (reconstruct the *current* input) pulls x away
from the memory term (which, with shift_key, encodes the *next* observation).

  python probe_think.py CKPT  [n_val_bytes]
"""
import json, math, sys, types, time
import torch
import torch.nn.functional as F
from exp_lm import build
from stage20_gpu_scaleup import load_enwik8_split

torch.set_num_threads(4)
ck = sys.argv[1]
nval = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
cfg = types.SimpleNamespace(d=256, emb=128, heads=8, d_head=32, dec_hidden=384, solver="picard",
                            write_at="obs", mlp=2.6667, epi=128, direct_read=False, shift_key=True,
                            a_init=0.0, conv=4, layer_kw="{}", d_model=416, layers=4, K=4, K_lo=1)
model = build("prismu", cfg)
model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
model.eval()
_, va = load_enwik8_split(1000, nval)
val = torch.frombuffer(bytearray(va), dtype=torch.uint8).long()
T = 256
n = (len(val) - 1) // T
xs = torch.stack([val[i * T: i * T + T + 1] for i in range(n)])

SC = {"s": (1.0, 1.0, 1.0, 1.0)}
for l in model.layers:
    orig = l._sweep
    def wrapped(X, x0, A, BU, Uf, R, P, scan, Bsz, T, g=None, mask=None, _o=orig, _l=l):
        i = _l._ix; _l._ix += 1
        if i >= 1:
            s1, s2, s3, sa = SC["s"]
            P = dict(P, pi1=P["pi1"] * s1, pi3=P["pi3"] * s3, alpha=P["alpha"] * sa,
                     pi2=None if P["pi2"] is None else P["pi2"] * s2)
        return _o(X, x0, A, BU, Uf, R, P, scan, Bsz, T, g, mask)
    l._sweep = wrapped


@torch.no_grad()
def bpc(K):
    tot = 0.0
    for i in range(0, n, 8):
        b = xs[i:i + 8]
        for l in model.layers:
            l._ix = 0
        out = model(b[:, :-1], K=K)
        tot += F.cross_entropy(out["logits"].reshape(-1, 256), b[:, 1:].reshape(-1), reduction="sum").item()
    return tot / (n * T) / math.log(2)


res = {}
for s in [tuple(float(v) for v in a.split(",")) for a in (sys.argv[3].split(";") if len(sys.argv) > 3 else
          ["1,1,1,1", "1,0.5,1,1", "1,0,1,1", "1,1,1,0.5", "1,1,1,0.25", "1,0,0.5,1"])]:
    SC["s"] = s
    row = {}
    for K in ([1] if s == (1, 1, 1, 1) else []) + [2, 4]:
        t = time.time(); row[K] = round(bpc(K), 4)
    res[str(s)] = row
    print(s, row, flush=True)
json.dump(res, open("probe_think.json", "w"), indent=1)
