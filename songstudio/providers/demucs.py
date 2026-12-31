"""分轨：Demucs，装在 Seed-VC 的环境里。"""
import os
import shutil
import subprocess
from pathlib import Path

from ..config import SEEDVC_DIR
from ..gpu import freest_gpu
from .base import STEMS, ProviderError


class Demucs:
    name = "demucs"

    def missing(self):
        python = SEEDVC_DIR / ".venv/bin/python"
        if not python.exists():
            return [str(python)]
        return [] if list((SEEDVC_DIR / ".venv/lib").glob("python*/site-packages/demucs")) else ["demucs（装在 Seed-VC 的环境里）"]

    def separate(self, source, folder):
        folder = Path(folder)
        tmp = Path(str(folder) + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            r = subprocess.run([str(SEEDVC_DIR / ".venv/bin/python"), "-m", "demucs", "-n", "htdemucs", "--mp3",
                                "--mp3-bitrate", "320", "-d", "cuda:0", "-o", str(tmp), "--filename", "{stem}.{ext}",
                                str(source)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=freest_gpu()), capture_output=True, text=True)
            made = [tmp / "htdemucs" / f"{k}.mp3" for k in STEMS]
            if r.returncode or not all(p.exists() for p in made):
                raise ProviderError((r.stderr or "")[-2000:] or "Demucs 没有写出全部轨道")
            folder.mkdir(parents=True, exist_ok=True)
            for p in made:
                shutil.move(str(p), str(folder / p.name))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
