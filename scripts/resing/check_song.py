"""Join rendered parts on the absolute time axis, mix them, and measure the result.

Same environment as auto_timeline.py. Measures the output against the timeline it was given.
"""
import argparse
import json
import subprocess
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import align_core as core
from hfa_align import Aligner
from voice_quality import Speaker, clean
from score_meta import hiss, join, level_lines, loudness, shares, soften, tame

ap = argparse.ArgumentParser()
for name in ("timeline", "vocals", "backing", "parts", "out", "model"):
    ap.add_argument(name, type=Path)
ap.add_argument("--ffmpeg", default=str(Path.home() / ".local/bin/ffmpeg"))
a = ap.parse_args()
a.out.mkdir(parents=True)
back, sr = sf.read(a.backing, dtype="float32", always_2d=True)
ref = sf.read(a.vocals, dtype="float32", always_2d=True)[0].mean(1)
song = json.loads(a.timeline.read_text(encoding="utf-8"))
raw = []
for f in sorted(a.parts.glob("part*/score.json")):
    for m in json.loads(f.read_text(encoding="utf-8")):
        raw.append((m["time"][0] / 1000, sf.read(f.parent / f"seg{int(m['index']):03}.wav", dtype="float32")[0], m["core"]))
raw.sort(key=lambda p: p[0])
# One overall gain, then small per-line moves so neighbouring lines keep the original dynamics.
lines = [(x["start"], x["end"]) for x in song["lines"]]
goal = np.array([loudness(ref, sr, *l) for l in lines])
sings = [[(a, b) for _, a, b in shares(p[2], lines)] for p in raw]
shift = np.median([loudness(ref, sr, a, b) - loudness(x, 24000, a - s, b - s) for (s, x, _), k in zip(raw, sings) for a, b in k])
parts = []
for (s, x, keep), k in zip(raw, sings):
    x = x * 10 ** (shift / 20)
    parts.append((s, level_lines(x, 24000, s, k, [loudness(ref, sr, *l) for l in k]), keep))
sung, swaps = join(parts, 24000, round(len(back) / sr * 24000))
sung, lowered = soften(sung, librosa.resample(ref, orig_sr=sr, target_sr=24000), 24000, [c for x in song["lines"] for c in x["chars"]])
print("压低突然变响的字", lowered)
# Consonants such as s, x, c may stand out as much as the original singer's do, not more.
usual = hiss(librosa.resample(ref, orig_sr=sr, target_sr=24000), 24000)
cap = float(np.percentile(usual[np.isfinite(usual)], 90)) if np.isfinite(usual).any() else 3.
print("齿音上限 dB", round(cap, 1), "压低的帧数", int((hiss(sung, 24000) > cap).sum()))
sung = tame(sung, 24000, cap)
lead = librosa.resample(sung, orig_sr=24000, target_sr=sr)[:len(back)]
lead = np.pad(lead, (0, len(back) - len(lead)))
print("交接点", len(swaps), "处，电平 dB", [round(loudness(sung, 24000, t - .02, t + .02)) for t in swaps])
print("相邻句音量差与原唱的偏差 dB，最大", round(float(np.abs(np.diff(
    np.array([loudness(lead, sr, *l) for l in lines]) - goal)).max(initial=0)), 1))
print("每 20 秒 RMS dB 原唱/重唱", [tuple(round(20 * np.log10(np.sqrt(np.mean(v[i:i + 20 * sr] ** 2)) + 1e-6)) for v in (ref, lead))
                              for i in range(0, len(lead) - sr, 20 * sr)])
# Passages outside the lyrics (la-la, humming, talking) keep the original voice.
stem, t = sf.read(a.vocals, dtype="float32", always_2d=True)[0][:len(back)], np.arange(len(back)) / sr
keep = np.zeros(len(back), np.float32)
for k in song.get("kept", []):
    keep = np.maximum(keep, np.clip(np.minimum(t - k["start"], k["end"] - t) / .03 + 1, 0, 1).astype(np.float32))
voice = lead[:, None] + stem * keep[:len(stem), None]
for name, audio in (("clean", voice), ("mix", back + voice)):
    sf.write(a.out / f"{name}.wav", audio, sr, subtype="FLOAT")
    subprocess.run([a.ffmpeg, "-v", "error", "-n", "-i", str(a.out / f"{name}.wav"), "-af",
                    "alimiter=limit=0.95:level=false:latency=true", "-b:a", "256k", str(a.out / f"{name}.mp3")], check=True)
chars = [c for x in song["lines"] for c in x["chars"]]
al = Aligner(a.model)
got, _ = al.align([x["text"].split() for x in song["lines"]],
               *al.posteriors(librosa.resample(lead, orig_sr=sr, target_sr=al.sr)), readings=[c["pinyin"] for c in chars])
err = np.array([g["start"] - c["start"] for g, c in zip(got, chars)])
print("咬字时间", core.evaluate([g["start"] for g in got], [c["start"] for c in chars]))
print("偏差超过 0.2 秒的字", [(c["text"], c["start"], round(e, 2)) for c, e in zip(chars, err) if abs(e) > .2])
print("发音得分中位", round(float(np.median([g["score"] for g in got])), 3),
      "偏低的字", [(g["text"], round(c["start"], 1), g["score"]) for g, c in zip(got, chars) if g["score"] < .03])
import torch
from preprocess.tools.note_transcription.modules.pe.rmvpe import RMVPE
pe = RMVPE("pretrained_models/SoulX-Singer-Preprocess/rosvot/rmvpe/model.pt", device="cpu")
x = librosa.resample(lead, orig_sr=sr, target_sr=24000)
f0 = np.concatenate([pe.get_pitch_batch(torch.from_numpy(p.copy())[None], sample_rate=24000, hop_size=240, lengths=[2000],
                                        fmax=900, fmin=50)[0][0][:2000]
                     for p in np.pad(x, (0, -len(x) % 480000)).reshape(-1, 480000)])
dev, dur, off = [], [], []
for c in chars:
    for n in c["notes"]:
        s = f0[round((n["start"] * .7 + n["end"] * .3) * 100):round((n["start"] * .2 + n["end"] * .8) * 100) + 1]
        s = s[s > 0]
        d = 69 + 12 * np.log2(np.median(s) / 440) - n["midi"] if len(s) else 99
        dev.append(abs(d)); dur.append(n["end"] - n["start"])
        if abs(d) > 1.5 and dur[-1] > .15:
            off.append((c["text"], round(n["start"], 1), n["midi"], round(float(d), 1)))
dev, dur = np.array(dev), np.array(dur)
print("音高：半个半音内时长占比", round(dur[dev <= .5].sum() / dur.sum(), 3), "一个半音内", round(dur[dev <= 1].sum() / dur.sum(), 3), "偏差大", off)
whole = np.concatenate([ref[round(a_ * sr):round(b_ * sr)] for a_, b_ in lines])
mine = np.concatenate([lead[round(a_ * sr):round(b_ * sr)] for a_, b_ in lines])
who = Speaker()
# The vowel carries the beat. Where it is off, the note has to start earlier or later.
beat = np.array([g["vowel"] - c.get("beat", c.get("vowel", g["vowel"])) for g, c in zip(got, chars)])
moves = {str(i): round(-float(e), 3) for i, e in enumerate(beat) if .08 <= abs(e) <= .3 and got[i]["score"] >= .03}
print("韵母起点偏差", np.percentile(beat, [1, 5, 50, 95, 99]).round(3), "需要移动", len(moves),
      [(chars[int(i)]["text"], round(chars[int(i)]["start"], 1), e) for i, e in moves.items()])
each = [[round(float(e), 3), round(float(b), 3), g["score"]] for e, b, g in zip(err, beat, got)]
report = dict(each=each, moves=moves, off_beat=float(np.clip(abs(beat) - .05, 0, .3).sum()), on_time=float((abs(err) <= .2).mean()), worst=float(abs(err).max()),
              in_tune=float(dur[dev <= 1].sum() / dur.sum()), similarity=float(who(whole, sr) @ who(mine, sr)),
              clean=clean(librosa.resample(mine, orig_sr=sr, target_sr=24000), 24000),
              clean_original=clean(librosa.resample(whole, orig_sr=sr, target_sr=24000), 24000))
print("音色相似度和干净程度", report)
(a.out / "report.json").write_text(json.dumps(report), encoding="utf-8")
