"""分轨（Demucs 4 轨）与混音（音量/静音/独奏/变速/变调）。不依赖 torch。"""
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .config import LIBRARY_DIR, SEEDVC_DIR, STEMS_DIR
from .gpu import freest_gpu
from .util import FFMPEG

STEMS = [("vocals", "🎤 人声"), ("drums", "🥁 鼓"), ("bass", "🎸 贝斯"), ("other", "🎹 其他乐器")]


def song_path(name: str) -> Path | None:
    return LIBRARY_DIR / f"{name}.mp3" if name else None


def stem_paths(name: str) -> list[Path]:
    return [STEMS_DIR / name / f"{k}.mp3" for k, _ in STEMS]


def has_stems(name: str) -> bool:
    return bool(name) and all(p.exists() for p in stem_paths(name))


def split(name: str, source=None) -> subprocess.CompletedProcess | None:
    """用 Demucs 拆 4 轨到 data/stems/<name>/。已存在返回 None。调用方负责加 GPU 锁。"""
    if has_stems(name):
        return None
    out = STEMS_DIR / name
    tmp = Path(str(out) + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=freest_gpu())
    r = subprocess.run([str(SEEDVC_DIR / ".venv/bin/python"), "-m", "demucs", "-n", "htdemucs", "--mp3",
                        "--mp3-bitrate", "320", "-d", "cuda:0", "-o", str(tmp), "--filename", "{stem}.{ext}",
                        str(source or song_path(name))], env=env, capture_output=True, text=True)
    src = tmp / "htdemucs"
    if r.returncode == 0 and src.is_dir():
        out.mkdir(parents=True, exist_ok=True)
        for k, _ in STEMS:
            shutil.move(str(src / f"{k}.mp3"), str(out / f"{k}.mp3"))
    shutil.rmtree(tmp, ignore_errors=True)
    return r


def mix(name, vols, mutes, solos, dst, tempo=100, pitch=0) -> list[int]:
    """按设置混音到 dst，返回实际参与的轨道下标。出错抛 ValueError。"""
    paths = stem_paths(name)
    if not all(p.exists() for p in paths):
        raise ValueError(f"「{name}」还没拆分，请先点「拆分轨道」。")
    on = [i for i in range(4) if solos[i]] if any(solos) else [i for i in range(4) if not mutes[i]]
    on = [i for i in on if vols[i] > 0]
    if not on:
        raise ValueError("所有轨道都静音了，没有声音可以混。")
    cmd = [FFMPEG, "-y"]
    for i in on:
        cmd += ["-i", str(paths[i])]
    chains = "".join(f"[{n}:a]volume={vols[i] / 100:.3f}[a{n}];" for n, i in enumerate(on))
    ins = "".join(f"[a{n}]" for n in range(len(on)))
    fx = (f",rubberband=tempo={tempo / 100:.4f}:pitch={2 ** (pitch / 12):.6f}:pitchq=quality"
          if (tempo != 100 or pitch) else "")
    cmd += ["-filter_complex", f"{chains}{ins}amix=inputs={len(on)}:normalize=0{fx},alimiter=limit=0.95",
            "-ac", "2", "-b:a", "320k", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise ValueError("混音失败：" + r.stderr[-300:])
    return on


def kind_of(mutes, solos) -> str:
    if list(solos) == [True, False, False, False]:
        return "清唱"
    if not any(solos) and list(mutes) == [True, False, False, False]:
        return "伴奏"
    return "混音"


def fx_text(tempo, pitch) -> str:
    parts = ([f"速度 {tempo}%"] if tempo != 100 else []) + ([f"音高 {pitch:+d} 半音"] if pitch else [])
    return ("（" + "，".join(parts) + "）") if parts else ""


def export_name(name: str, kind: str) -> str:
    m = re.match(r"^(.*?)-\d{4}-\d{6}", name)
    title = m.group(1) if m else name
    return f"{title}-{datetime.now():%m%d-%H%M%S}-{kind}.mp3"


def export_stems(name: str) -> Path:
    d = LIBRARY_DIR / "分轨" / name
    d.mkdir(parents=True, exist_ok=True)
    for p, (_, label) in zip(stem_paths(name), STEMS):
        shutil.copy(p, d / (label.split(" ")[1] + ".mp3"))
    return d
