"""Reference voices from authorized music and synthetic designer presets."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import design, jobs, phrasing, voice, voice_style
from .config import VOICE_DIR

PREFIX = "preset:"


def choices():
    data = voice.catalog()
    sources = data.get("extracted", {}).values()
    entries = [(("歌曲 · " if k in sources else "录音 · ") + v, k)
               for k, v in data["items"].items()]
    entries.extend(("预设 · "+name, PREFIX+name) for name in design.presets("singer"))
    return dict(choices=entries, value=data["current"])


def clip(stem, dest):
    # Score continuous sections by number of active frames, then level.
    data, sr = sf.read(stem, always_2d=True, dtype="float32")
    x = data.mean(axis=1)
    hop = sr//10
    n = len(x)//hop
    if n < 30:
        raise ValueError("人声过短，请选择更长的片段。")
    rms = np.sqrt(np.mean(x[:n*hop].reshape(n,hop)**2, axis=1))
    active = rms > max(.003, np.percentile(rms,95)*.14)
    size = min(n, 180, max(40, int(active.sum()*1.5)))
    score = np.convolve(active + np.minimum(rms, .2), np.ones(size), "valid")
    start = int(score.argmax())
    if active[start:start+size].sum() < max(25, size*.25):
        raise ValueError("未找到足够清晰的连续人声，请试用独唱片段。")
    y = x[start*hop:(start+size)*hop]
    sf.write(dest, y*(.85/max(abs(y))), sr)


def separate(engine, lock, source, dest):
    with tempfile.TemporaryDirectory() as tmp, lock(), engine.lm_parked():
        stems = phrasing.split(source, Path(tmp)/"split")
        clip(stems/"vocals.wav", dest)
        jobs.checkpoint()


def preset(engine, lock, name):
    values = design.presets("singer").get(name)
    if not values:
        raise ValueError("预设已不存在，请重新选择。")
    caption = design.vocal(values)+". Solo a cappella, clear dry vocals, immediate singing, no instruments"
    digest = hashlib.sha256(caption.encode()).hexdigest()
    dest = VOICE_DIR/("preset-"+digest+".wav")
    if not dest.is_file():
        song = engine.generate(caption, "[Chorus]\n晚风吹过旧街道\n我还记得你的微笑\n星光落在我的肩上\n轻声唱到天亮", 90, 15, "zh", seed=1267)
        jobs.checkpoint()
        with tempfile.TemporaryDirectory(dir=VOICE_DIR) as tmp:
            wav = Path(tmp)/"sample.wav"
            separate(engine, lock, song["path"], wav)
            wav.replace(dest)
    return dest


def extract(engine, lock, source, name):
    with open(source, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    data = voice.catalog()
    key = data.get("extracted", {}).get(digest)
    if key in data["items"] and voice.paths(key)[1].is_file():
        return key, data["items"][key]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp)/"sample.wav"
        separate(engine, lock, source, wav)
        jobs.saving()
        voice_style.remember(source)
        return voice.save_extracted(digest, name, wav)


def keep(source, vocals, title="", turns=None, least=15):
    """Put the singers of an analysed song on the voice list. Returns the names that are new.

    turns: [(time, singer)] every five seconds when the singers are known; each one with `least` seconds gets a
    voice of their own. A song that is already there, or that the user took off the list, is left alone.
    """
    with open(source, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    title = (title or Path(source).stem).strip()
    heard = {}
    for at, who in turns or []:
        heard.setdefault(who, []).append(at)
    singers = [w for w in sorted(heard, key=lambda w: -len(heard[w])) if len(heard[w]) * 5 >= least] or [None]
    known, new = voice.catalog().get("extracted", {}), []
    for n, who in enumerate(singers, 1):
        key = digest if n == 1 else f"{digest}:{n}"
        if key in known:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            stem, wav = Path(tmp)/"stem.wav", Path(tmp)/"sample.wav"
            if len(singers) == 1:
                stem = vocals
            else:
                x, sr = sf.read(vocals, always_2d=True, dtype="float32")
                mine = np.zeros(len(x), bool)
                for at in heard[who]:
                    mine[round(at*sr):round((at+5)*sr)] = True
                sf.write(stem, x[mine], sr)
            try:
                clip(stem, wav)
            except ValueError:
                continue
            new.append(voice.save_extracted(key, title[:26] + (f" 歌手{n}" if n > 1 else ""), wav)[1])
    return new
