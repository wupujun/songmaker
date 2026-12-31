"""One sung phrase of a voice with its score, for singing other songs with that voice.

usage: voice_prompt.py <aligner model> <vocals.wav> <out folder> [--timeline checked.json]
Without a timeline the syllables are found by ear (hum.py), so any recording of singing will do.
Writes prompt.wav/prompt.json, and the same from a cleaned recording in <out>/clean.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from pypinyin import Style, lazy_pinyin
from denoise import denoise
from score_meta import known_reading, segments
from voice_quality import Speaker, best_prompt, clean

LEVEL = .195  # as in render_score.py
ap = argparse.ArgumentParser()
for name in ("model", "vocals", "out"):
    ap.add_argument(name, type=Path)
ap.add_argument("--timeline", type=Path)
a = ap.parse_args()
phones = set(json.loads(Path("soulxsinger/utils/phoneme/phone_set.json").read_text(encoding="utf-8")))
if a.timeline:
    song = json.loads(a.timeline.read_text(encoding="utf-8"))
else:
    with tempfile.TemporaryDirectory() as tmp:
        found = Path(tmp) / "hum.json"
        run = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).with_name("hum.py")), a.model, a.vocals, found],
                             capture_output=True, text=True)
        if run.returncode:
            raise ValueError("这段录音里找不到清楚的演唱，不能用来照谱唱。")
        song = json.loads(found.read_text(encoding="utf-8"))
for c in (c for x in song["lines"] for c in x["chars"]):
    own = lazy_pinyin(c["text"], style=Style.TONE3, neutral_tone_with_five=True)[0]
    reading = known_reading(c["pinyin"], own, phones)
    if not reading:
        raise ValueError("参考录音里有演唱模型不认识的读音。")
    c["pinyin"] = reading
wav = librosa.load(a.vocals, sr=24000)[0]
part = lambda m: wav[round(m["time"][0] * 24):round(m["time"][1] * 24)]
fit = [m for m in segments(song, len(wav) / 24000) if 4000 <= m["time"][1] - m["time"][0] <= 12500]
fit = [m for m in fit if m["time"][1] - m["time"][0] >= 6000] or fit
if not fit:
    raise ValueError("参考录音里没有连续 4 秒以上的演唱。")
who = Speaker()
typical = who(np.concatenate([part(m) for m in fit]), 24000)
rows = [(float(who(part(m), 24000) @ typical), clean(part(m), 24000)) for m in fit]
usual, best = clean(wav, 24000), max(r[0] for r in rows)
tidy = max((i for i in range(len(fit)) if rows[i][0] >= best - .12), key=lambda i: rows[i][1])


def write(folder, m, x):
    folder.mkdir(parents=True, exist_ok=True)
    x = x * min(LEVEL / np.sqrt(np.mean(x ** 2)), .98 / abs(x).max())
    sf.write(folder / "prompt.wav", x, 24000)
    (folder / "prompt.json").write_text(json.dumps([dict(m, time=[0, round(len(x) / 24)])], ensure_ascii=False), encoding="utf-8")


pick = best_prompt(rows, usual)
write(a.out, fit[pick], part(fit[pick]))
write(a.out / "clean", fit[tidy], denoise(part(fit[tidy]), 24000, most=18, over=2., tail=.8))
print("参考句", fit[pick]["time"], [round(v, 2) for v in rows[pick]], "干净", fit[tidy]["time"], [round(v, 2) for v in rows[tidy]])
