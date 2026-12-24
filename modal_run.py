"""
Run a PRISM experiment script on a Modal GPU (alternative to kaggle_run.py).

Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment (never commit them).
The repo's .py files are shipped with the image; enwik8 is cached on a Modal volume.

  python modal_run.py <gpu> <slug> <script.py> [args...]
      gpu: T4 | L4 | A10G | A100 | H100 ...
  results land in modal_out/<slug>/ (results json + log + *_lm.pt)

Note: off Kaggle, load_enwik8_split takes enwik8[:n_train] / the next n_val bytes, which is not
the Kaggle valid file. Compare runs only against baselines run here too.
"""
import os, sys
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("prism")
vol = modal.Volume.from_name("prism-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "flash-linear-attention")
         .add_local_dir(ROOT, "/root/prism",
                        ignore=lambda p: not str(p).endswith(".py")
                        or any(s in Path(p).parts for s in (".git", "kaggle_out", "modal_out", "__pycache__"))))


def _run(script: str, args: list) -> dict:
    import subprocess, glob
    os.chdir("/root/prism")
    env = dict(os.environ, ENWIK8_ZIP="/data/enwik8.zip")
    p = subprocess.run([sys.executable, script, *args], env=env, capture_output=True, text=True)
    vol.commit()
    out = {"log": p.stdout + p.stderr, "returncode": p.returncode, "files": {}}
    for f in glob.glob("*.json") + glob.glob("*_lm.pt"):
        out["files"][f] = open(f, "rb").read()
    return out


FUNCS = {g: app.function(image=image, gpu=g, timeout=4 * 3600, volumes={"/data": vol},
                         name=f"run_{g.lower().replace('-', '_')}", serialized=True)(_run)
         for g in ("T4", "L4", "A10G", "A100", "H100")}


def main():
    gpu, slug, script, *args = sys.argv[1:]
    dest = ROOT / "modal_out" / slug
    dest.mkdir(parents=True, exist_ok=True)
    with modal.enable_output(), app.run():
        res = FUNCS[gpu].remote(script, args)
    (dest / f"{slug}.log").write_text(res["log"])
    for name, data in res["files"].items():
        (dest / name).write_bytes(data)
    print(res["log"][-2000:])
    print(f"exit={res['returncode']} → {dest}")


if __name__ == "__main__":
    main()
