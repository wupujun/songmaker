"""Compare a re-sung vocal with the original singer place by place and list what a listener would notice.

Averages over a song hide local faults; this looks at every syllable, pause, phrase and join on its own.
Same environment as check_song.py, whose report.json it needs.

usage: accept.py timeline.json vocals.wav result_dir parts_dir   ->  result_dir/faults.json
"""
import json
import re
import sys
from pathlib import Path
import numpy as np

HOP, RATE = .01, 24000
NOISY = re.compile(r"en_(S|SH|CH|JH|F|TH|HH|Z|T|K|P|V|DH)\b|(zh|ch|sh|[zcsjqxfhkptr])[a-z]")  # these start with breath noise
LIMITS = dict(vowel=.15, breath=.09, hole=.12, hiss=.17, pitch=.2, loud=7., voice=.6, join=-30.)
MOST = .1  # faults per syllable: clips the listener approved had .06-.08, rejected songs .15-.21
WORST = ("没唱", "混入原声", "音色不像", "接口在唱的中间")  # one of these is enough


def runs(mask, least=1):
    """(first, last + 1) of every stretch of True at least `least` frames long."""
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b)) for a, b in edge.reshape(-1, 2) if b - a >= least]


def level(x, sr=RATE):
    """dB per 10 ms."""
    n = round(sr * HOP)
    x = x[:len(x) // n * n].reshape(-1, n)
    return 10 * np.log10(np.convolve((x ** 2).mean(1), np.ones(3) / 3, "same") + 1e-9)


def loud_part(db, f0):
    """Usual level of the sung frames; everything else is judged against it."""
    return float(np.percentile(db[f0 > 0], 60)) if (f0 > 0).any() else 0.


def vowels(chars, each):
    return [dict(kind="元音早了" if e[1] < 0 else "元音晚了", at=c["start"], by=round(e[1], 2), text=c.get("word") or c["text"])
            for c, e in zip(chars, each) if abs(e[1]) > LIMITS["vowel"] and e[2] >= .02]


def noisy(before, now):
    """Whether speech itself makes noise between the vowels of two neighbouring syllables."""
    tail = re.split(r"\d", before["pinyin"][3:])[-1] if before["pinyin"].startswith("en_") else ""
    return bool(NOISY.match(now["pinyin"]) or re.search(r"-(S|SH|CH|JH|F|TH|Z|T|K|P)\b", tail))


def pauses(lines, sound, sound0):
    """Hiss, breaths and holes between the vowels of a phrase that the original singer does not have there.

    sound: (level, level above 2.5 kHz, pitch) per 10 ms, both levels against the usual level of the voice.
    A closed mouth is quiet above 2.5 kHz; a breath is not.
    """
    def measure(db, high, f0, part):
        db, high, f0 = db[part], high[part], f0[part]
        hiss = (high > -10) & (db < -2) & ((f0 <= 0) | (high > db + 3))
        return hiss.sum() * HOP, ((db < -28) & ~hiss).sum() * HOP
    out = []
    for line in lines:
        for before, c in zip(line["chars"], line["chars"][1:]):
            was, now = (x.get("beat", x.get("vowel", x["start"])) for x in (before, c))
            part = slice(round(max(was + .1, now - .5) / HOP), round(now / HOP) + 1)
            hiss, hole = measure(*sound, part)
            hiss0, hole0 = measure(*sound0, part)
            row = dict(at=round(max(was + .1, c["start"] - .1), 2), text=c.get("word") or c["text"])
            speech = noisy(before, c)
            if hiss > max(LIMITS["hiss" if speech else "breath"], hiss0 + .07):
                out.append(row | dict(kind="噪声把词冲断" if speech else "多了吸气声", by=round(hiss, 2)))
            if hole > hole0 + LIMITS["hole"]:
                out.append(row | dict(kind="多了停顿", by=round(hole, 2)))
    return out


def pitches(lines, f0, f00):
    """Stretches off both the original's pitch and the written note (the original's own reading may be an octave out)."""
    out, both = [], np.zeros(len(f0), bool)
    for n in (n for x in lines for c in x["chars"] for n in c["notes"]):
        a, b = round(n["start"] / HOP), round(n["end"] / HOP)
        sung = f0[a:b][f0[a:b] > 0]
        if len(sung) and abs(69 + 12 * np.log2(np.median(sung) / 440) - n["midi"]) > 1.5:
            both[a:b] = (f0[a:b] > 0) & (f00[a:b] > 0)
    d = np.zeros(len(f0))
    d[both] = 12 * np.log2(f0[both] / f00[both])
    for line in lines:
        a, b = round(line["start"] / HOP), round(line["end"] / HOP)
        for s, e in runs(abs(d[a:b]) > 1.5, round(LIMITS["pitch"] / HOP)):
            out.append(dict(kind="音高偏", at=round((a + s) * HOP, 2), by=round(float(np.median(d[a + s:a + e])), 1), text=""))
    return out


def louds(chars, db, db0):
    """Syllables that stand out from, or sink below, the original's rise and fall."""
    d = [float(np.percentile(db[s:e], 80) - np.percentile(db0[s:e], 80)) if e - s >= 8 else 0.
         for s, e in ((round(c["start"] / HOP), round(c["end"] / HOP)) for c in chars)]
    return [dict(kind="突然变响" if x > 0 else "突然变轻", at=c["start"], by=round(x, 1), text=c.get("word") or c["text"])
            for c, x in zip(chars, d) if abs(x) > LIMITS["loud"]]


def original(ai, ref, sr=RATE):
    """Stretches where the result is the original recording itself."""
    n = round(sr * .05)
    m = min(len(ai), len(ref)) // n
    a, b = ai[:m * n].reshape(m, n), ref[:m * n].reshape(m, n)
    p = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    same = ((a * b).sum(1) > .98 * p) & (np.sqrt((b ** 2).mean(1)) > 3e-3)
    return [(s * .05, e * .05) for s, e in runs(same, 6)]


def silent(db, db0, f00, least=.5):
    """Stretches where the original sings and the result has no voice at all: a line that got lost."""
    lost = (f00 > 0) & (db0 > -15) & (db < -35)
    near = np.convolve(lost, np.ones(100), "same") >= least / HOP  # half a second within one second
    out = []
    for s, e in runs(near):
        size = lost[max(0, s - 50):e + 50].sum() * HOP  # an echo or an ad-lib of half a second is no lost line
        out.append(dict(kind="没唱" if size >= 1 else "少唱一声", at=round(s * HOP, 2), by=round(float(size), 2), text=""))
    return out


def own_voice(kept, like):
    """Kept stretches that are the main singer after all. Another singer's lines are meant to stay."""
    named = [k for k in kept if k.get("why") not in (None, "歌词没写")]
    return [k for k in named if like(k["start"], k["end"]) >= LIMITS["voice"]]


def phrases(lines, least=3., most=8.):
    """Neighbouring lines joined until long enough to judge a voice."""
    out = []
    for x in lines:
        if out and x["start"] - out[-1][1] < 2 and (out[-1][1] - out[-1][0] < least or x["end"] - out[-1][0] <= most):
            out[-1][1] = x["end"]
        else:
            out.append([x["start"], x["end"]])
    return [p for p in out if p[1] - p[0] >= least]


def main():
    import librosa
    import soundfile as sf
    import torch
    from scipy.signal import butter, sosfilt
    from preprocess.tools.note_transcription.modules.pe.rmvpe import RMVPE
    from voice_quality import Speaker
    timeline, vocals, result, sung = map(Path, sys.argv[1:5])
    song = json.loads(timeline.read_text(encoding="utf-8"))
    lines, chars = song["lines"], [c for x in song["lines"] for c in x["chars"]]
    each = json.loads((result / "report.json").read_text(encoding="utf-8"))["each"]
    ai, ref = (librosa.load(f, sr=RATE, mono=True)[0] for f in (result / "clean.wav", vocals))
    pe = RMVPE("pretrained_models/SoulX-Singer-Preprocess/rosvot/rmvpe/model.pt", device="cpu")

    def pitch(x):
        return np.concatenate([pe.get_pitch_batch(torch.from_numpy(p.copy())[None], sample_rate=RATE, hop_size=240, lengths=[2000],
                                                  fmax=900, fmin=50)[0][0][:2000]
                               for p in np.pad(x, (0, -len(x) % 480000)).reshape(-1, 480000)])
    f0, f00 = pitch(ai), pitch(ref)
    db, db0 = level(ai), level(ref)
    sos = butter(4, 2500, "high", fs=RATE, output="sos")
    high, high0 = level(sosfilt(sos, ai)), level(sosfilt(sos, ref))
    n = min(map(len, (f0, f00, db, db0)))
    f0, f00, db, db0, high, high0 = (x[:n] for x in (f0, f00, db, db0, high, high0))
    db, db0, high, high0 = (x - loud_part(x, p) for x, p in ((db, f0), (db0, f00), (high, f0), (high0, f00)))
    faults = vowels(chars, each) + pauses(lines, (db, high, f0), (db0, high0, f00)) + pitches(lines, f0, f00) + louds(chars, db, db0) 
    alone = f00.copy()
    if song.get("clip"):  # a passage: the next line may begin before it ends
        alone[:round(lines[0]["start"] / HOP)] = alone[round(lines[-1]["end"] / HOP):] = 0
    faults += silent(db, db0, alone)
    who, cut = Speaker(), lambda x, a, b: x[round(a * RATE):round(b * RATE)]
    whole = who(np.concatenate([cut(ref, x["start"], x["end"]) for x in lines]), RATE)
    held = own_voice(song.get("kept", []), lambda a, b: float(who(cut(ref, a, b), RATE) @ whole))
    left = [(s, e) for s, e in original(ai, ref) if any(s < x["end"] and e > x["start"] for x in lines + held)]
    faults += [dict(kind="混入原声", at=round(s, 2), by=round(e - s, 2), text="") for s, e in left]
    voices = []
    for a, b in phrases(lines):
        mine, own = float(who(cut(ai, a, b), RATE) @ whole), float(who(cut(ref, a, b), RATE) @ whole)
        voices.append([round(a, 1), round(b, 1), round(mine, 2), round(own, 2)])
        if mine < LIMITS["voice"]:
            faults.append(dict(kind="音色不像", at=round(a, 2), by=round(mine, 2), text=""))
    cores = sorted(m["core"] for f in sung.glob("part*/score.json") for m in json.loads(f.read_text(encoding="utf-8")))
    for (_, e), (s, _) in zip(cores, cores[1:]):
        if s - e < .06:
            k = round((s + e) / 2 / HOP)
            v = float(min(db[k - 2:k + 3].max(), 99))
            if v > LIMITS["join"]:
                faults.append(dict(kind="接口在唱的中间", at=round((s + e) / 2, 2), by=round(v), text=""))
    share = round(len(faults) / max(1, len(chars)), 3)
    passed = share <= MOST and not any(x["kind"] in WORST for x in faults)
    faults.sort(key=lambda x: x["at"])
    for x in faults:
        x["at"] = round(float(x["at"]), 2)
    (result / "faults.json").write_text(json.dumps(dict(passed=passed, share=share, faults=faults, voices=voices, syllables=len(chars)), ensure_ascii=False), encoding="utf-8")
    print("验收", "通过" if passed else "没通过", len(faults), "处 /", len(chars), "字")
    for x in faults:
        print(f"{x['at']:7.2f} {x['kind']} {x['by']} {x['text'] if x['text'].isascii() else ''}")
    print("各段音色 起 止 AI 原唱", voices)


if __name__ == "__main__":
    main()
