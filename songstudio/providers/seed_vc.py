"""换声：Seed-VC。当成单独的程序运行，不引用它的代码（GPL-3.0）。"""
import os
import subprocess
from pathlib import Path

from ..config import CFG, SCRIPTS_DIR, SEEDVC_DIR
from ..gpu import freest_gpu
from .base import ProviderError


class SeedVC:
    name = "seed_vc"

    def missing(self):
        return [str(p) for p in (SEEDVC_DIR / ".venv/bin/python", SEEDVC_DIR / "inference.py") if not p.exists()]

    def convert(self, song, reference, out, shift=0):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=freest_gpu(),
                   PATH=os.path.expanduser("~/.local/bin:") + os.environ.get("PATH", ""))
        steps = CFG.get("voice", {}).get("diffusion_steps", 20)
        r = subprocess.run([str(SEEDVC_DIR / ".venv/bin/python"), str(SCRIPTS_DIR / "clone_sing.py"),
                            str(Path(song).resolve()), str(reference), str(Path(out).resolve()), str(int(shift)), str(steps)],
                           cwd=SEEDVC_DIR, env=env, capture_output=True, text=True)
        if r.returncode or not Path(out).exists():
            Path(out).unlink(missing_ok=True)
            raise ProviderError((r.stdout + r.stderr)[-2000:] or "Seed-VC 没有写出文件")
