"""How a person sang one line: when each character starts and ends, how loud it is and how its pitch moves.

Run by songstudio.resing.call. The recording stays where it is; only the measurements are written.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

LONG = 300  # seconds of a recording that are looked at
PAUSE = 1.2  # a longer silence parts two tries, or a word spoken before from the singing
CLEAR = .13  # the words fit worse than this when something else was sung or it breaks off; good singing has .25 to .4


def measured(chars, f0, db):
    """Characters with the level of their vowel; f0 in cents and db have 50 values a second."""
    out = []
    for c in chars:
        a, b = round(c["vowel"] * 50), max(round(c["end"] * 50), round(c["vowel"] * 50) + 2)
        part = db[a:b]
        out.append(dict(text=c["text"], start=c["start"], vowel=c["vowel"], end=c["end"], score=c["score"],
                        db=round(float(np.percentile(part, 70)), 1) if len(part) else None))
    return dict(chars=out, f0=[round(float(x)) for x in f0], db=[round(float(x), 1) for x in db])


def clear(scores):
    """How well the words fit: half of them well is not enough, a try that breaks off squeezes the rest in."""
    return float(np.median(scores) + np.percentile(scores, 20)) / 2


def tries(db, least):
    """[(start, end)] in seconds of the stretches with sound, parted by long silences; least: the shortest that can hold the words."""
    on = np.flatnonzero(db > np.percentile(db, 98) - 30)
    if not len(on):
        return []
    cut = np.flatnonzero(np.diff(on) > PAUSE * 50)
    spans = [(max(0, a / 50 - .3), (b + 1) / 50 + .4) for a, b in zip(on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]])]
    return [(a, b) for a, b in spans if b - a - .7 >= least]


def main():
    import librosa
    import score_style as style
    from hfa_align import Aligner
    ap = argparse.ArgumentParser()
    ap.add_argument("sound", type=Path)
    ap.add_argument("aligner", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--words", required=True)
    ap.add_argument("--readings", type=json.loads)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    raw = subprocess.run([a.ffmpeg, "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(a.sound), "-t", str(LONG), "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw[:len(raw) // 4 * 4], np.float32)
    if len(x) < 44100 * .5 or abs(x).max() < .01:
        raise SystemExit("错误：录音里几乎没有声音，请重录。")
    x = x * (.5 / abs(x).max())
    tool = Aligner(a.aligner)
    logits, edges = tool.posteriors(librosa.resample(x, orig_sr=44100, target_sr=tool.sr))
    db, rate, found = style.level(x, 44100), tool.sr / tool.hop, []
    for s, e in tries(db, .13 * len(a.words)) or [(0, len(x) / 44100)]:  # the try in which the words are clearest
        i, j = int(s * rate), min(logits.shape[1], int(e * rate))
        got, _ = tool.align([[a.words]], logits[:, i:j], edges[i:j], vowel_min=.06, readings=a.readings)
        for c in got:
            c.update({k: round(c[k] + i / rate, 4) for k in ("start", "vowel", "end")})
        found.append((clear([c["score"] for c in got]), got))
    print("唱了几遍，各有多清楚", [round(f, 2) for f, _ in found])
    best, chars = max(found, key=lambda f: f[0])
    if best < CLEAR:
        raise SystemExit("错误：录音和这句的词对不上，请照着词再录一遍。")
    ends, _ = style.release([(c["start"], c["end"]) for c in chars], db)
    for c, (_, e) in zip(chars, ends):
        c["end"] = round(float(max(e, c["vowel"] + .04)), 3)
    f0 = style.ears()(librosa.resample(x, orig_sr=44100, target_sr=24000))
    a.out.write_text(json.dumps(measured(chars, f0, db), ensure_ascii=False), encoding="utf-8")
    print([(c["text"], c["start"], c["vowel"], c["end"], c["score"]) for c in chars])


if __name__ == "__main__":
    main()
