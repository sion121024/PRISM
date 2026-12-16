"""Locate the L=32768, B=1 failure: each case in its own process (a CUDA error poisons the context)."""
import subprocess, sys, json

CASE = r'''
import sys, json, traceback, torch
sys.path.insert(0, ".")
import prism.unified as U
from exp_recall import make_parser, build
mode, T, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = make_parser().parse_args(["--solver", "picard", "--device", "cuda"])
dev = torch.device("cuda")
try:
    if part == "scan":
        la = -torch.rand(1, T, 256, device=dev); b = torch.randn(1, T, 256, device=dev, requires_grad=True)
        U.linear_scan(la, b, torch.zeros(1, 256, device=dev)).sum().backward()
    elif part == "mem":
        H, dk = 4, 32
        z = lambda *s: torch.randn(*s, device=dev, requires_grad=True)
        R, S = U.chunk_delta_rule(torch.zeros(1, H, dk, dk, device=dev), z(1, T, H, dk), z(1, T, H, dk), z(1, T, H, dk),
                                  torch.rand(1, T, H, device=dev), torch.rand(1, T, H, device=dev))
        R.sum().backward()
    else:
        m = build("prismu", 129, cfg).to(dev).train()
        x = torch.randint(0, 129, (1, T), device=dev)
        if mode == "graph":
            from prism.train_utils import GraphedTrainer
            import time
            tr = GraphedTrainer(m, (1, T), dev)
            t0 = time.time()
            for _ in range(10):   # several steps so every K in K_train gets its graph
                tr(x)[:, -1].logsumexp(-1).sum().backward()
                torch.cuda.synchronize()
                print(json.dumps({"T": T, "graphs": sorted(tr.graphs), "sec": round(time.time() - t0, 1),
                                  "peak_MiB": round(torch.cuda.max_memory_allocated() / 2**20)}), flush=True)
            lg = tr(x)
        else:
            lg = m(x, K=4)["logits"]
        lg[:, -1].logsumexp(-1).sum().backward()
    torch.cuda.synchronize()
    print(json.dumps({"mode": mode, "T": T, "part": part, "ok": True,
                      "peak_MiB": round(torch.cuda.max_memory_allocated() / 2**20)}))
except BaseException as e:
    tb = traceback.format_exc().strip().splitlines()
    print(json.dumps({"mode": mode, "T": T, "part": part, "ok": False, "err": f"{type(e).__name__}: {str(e)[:200]}",
                      "where": [l for l in tb if l.strip().startswith("File")][-4:]}))
'''

for part, mode in [("model", "graph")]:
    for T in ([8192, 16384, 32768, 65536] if mode == "eager" else [32768, 65536]):
        try:
            r = subprocess.run([sys.executable, "-c", CASE, mode, str(T), part], capture_output=True, text=True, timeout=1500)
        except subprocess.TimeoutExpired:
            print(json.dumps({"part": part, "mode": mode, "T": T, "err": "timeout 1500s"}), flush=True); continue
        out = [l for l in r.stdout.splitlines() if l.startswith("{")]
        print("\n".join(out) if out else json.dumps({"part": part, "mode": mode, "T": T, "stderr": r.stderr[-600:]}), flush=True)
