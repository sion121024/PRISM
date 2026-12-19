"""
Run a PRISM experiment script on a Kaggle T4 from the command line.

The repo source is embedded as a base64 tarball (same scheme as kaggle_mcp/).
Needs ~/.kaggle/kaggle.json (never commit it).

  python kaggle_run.py push  <slug> <script.py> [args...]
  python kaggle_run.py status <slug>
  python kaggle_run.py pull  <slug> [dest_dir]
"""

import base64, io, json, sys, tarfile, tempfile, textwrap
from pathlib import Path

import kaggle

ROOT = Path(__file__).parent
SKIP_DIRS = {".git", "__pycache__", ".claude", "kaggle_mcp", "kaggle_out", "checkpoints"}


def _tarball_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for src in sorted(ROOT.rglob("*.py")):
            rel = src.relative_to(ROOT)
            if set(rel.parts[:-1]) & SKIP_DIRS:
                continue
            tar.add(src, arcname=str(rel))
    return base64.b64encode(buf.getvalue()).decode()


def _build_runner(script: str, args: list) -> str:
    return textwrap.dedent(f"""\
        import base64, io, tarfile, os, sys, subprocess
        dst = '/kaggle/working/prism'
        os.makedirs(dst, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{_tarball_b64()}")), mode='r:gz') as t:
            t.extractall(dst)
        os.chdir(dst)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'flash-linear-attention'], check=False)
        import torch
        print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), flush=True)
        cmd = [sys.executable, '-u', {script!r}] + {args!r} + ['--device', 'cuda']
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with open('/kaggle/working/output.txt', 'w') as f:
            for line in proc.stdout:
                print(line, end='', flush=True); f.write(line); f.flush()
        proc.wait()
        print('exit', proc.returncode)
    """)

USER = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
DATASETS = ["nguyenatu/enwik8"]


def api():
    a = kaggle.KaggleApi()
    a.authenticate()
    return a


def push(slug, script, args):
    runner = _build_runner(script, list(args))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "run.py").write_text(runner)
        meta = {
            "id": f"{USER}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": [],
        }
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        r = api().kernels_push(tmp)
        print(getattr(r, "url", r), getattr(r, "error", ""))


def status(slug):
    s = api().kernels_status(f"{USER}/{slug}")
    print(getattr(s, "status", s), getattr(s, "failure_message", "") or "")


def pull(slug, dest):
    Path(dest).mkdir(parents=True, exist_ok=True)
    api().kernels_output(f"{USER}/{slug}", path=dest, quiet=True)
    for f in sorted(Path(dest).iterdir()):
        print(f, f.stat().st_size)


if __name__ == "__main__":
    cmd, slug = sys.argv[1], sys.argv[2]
    if cmd == "push":
        push(slug, sys.argv[3], sys.argv[4:])
    elif cmd == "status":
        status(slug)
    elif cmd == "pull":
        pull(slug, sys.argv[3] if len(sys.argv) > 3 else f"kaggle_out/{slug}")
