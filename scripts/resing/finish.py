"""Finish a re-sung voice: the tone of the original, its rise and fall on every character, and the treble the model cannot make.

SoulX-Singer gives 24 kHz sound, so nothing above 12 kHz, and it gets no loudness. Passages kept from the original are left alone.

usage: finish.py <original.json> <target.json> <vocals.wav> <sung.wav> <out.wav>
"""
import json
import sys

import librosa
import numpy as np
import soundfile as sf

import score_style as style

SIZE, HOP = 2048, 512
TOP = 11800  # Hz where the model's sound ends
MOVED = .011


def times(c):
    """Where the character was in the original: `at` when the new words moved it."""
    return c.get("at") or [c["start"], c["end"]]


def same_times(a, b):
    return len(a) == len(b) and all(abs(s - t) < MOVED for x, y in zip(a, b) for s, t in zip(times(x), times(y)))


def by_character(have, want, chars):
    """Gain in dB, 50 a second, that gives every character the loudness it had. For other words: their consonants lie elsewhere."""
    at, gain = [], []
    for c in chars:
        a, b = style.frame(c["start"]), max(style.frame(c["end"]), style.frame(c["start"]) + 2)
        if len(want[a:b]) and len(have[a:b]):
            at.append((a + b) / 2)
            gain.append(np.percentile(want[a:b], 75) - np.percentile(have[a:b], 75))
    if not at:
        return np.zeros(len(have))
    middle = np.median(gain)
    return np.interp(np.arange(len(have)), at, middle + np.clip(np.array(gain) - middle, -7, 7))


def loudness(x, y, old, new):
    """Gain in dB, 50 a second, for the sung x (24 kHz) after the original y (24 kHz)."""
    have, want = style.level(x, 24000), style.level(y, 24000)
    n = min(len(have), len(want))
    have, want, gain = have[:n], want[:n], np.zeros(n)
    was = {round(l["chars"][0]["start"], 2): l for l in old["lines"] if l["chars"]}
    for line in (l for l in new["lines"] if l["chars"]):
        o = was.get(round(times(line["chars"][0])[0], 2))
        if not o or not same_times(o["chars"], line["chars"]):
            continue
        a, b = style.frame(max(0, line["start"] - .1)), min(style.frame(line["end"] + .3), n)
        if o["text"] == line["text"]:
            z = x[a * 480:b * 480]
            gain[a:b] = (style.level(style.follow(z, 24000, want[a:b]), 24000) - style.level(z, 24000))[:b - a]
        else:
            gain[a:b] = by_character(have, want, line["chars"])[a:b]
    k = np.hanning(7)[1:-1]
    return np.convolve(np.pad(np.clip(gain, -25, 12), 2, mode="edge"), k / k.sum(), "valid")


def smooth(v, octaves):
    """Average over a part of an octave around every bin."""
    total, k = np.cumsum(np.r_[0, v]), np.arange(len(v))
    lo = np.clip(np.round(k * 2 ** (-octaves / 2)).astype(int), 0, len(v) - 1)
    hi = np.clip(np.round(k * 2 ** (octaves / 2)).astype(int) + 1, 1, len(v))
    return (total[hi] - total[lo]) / (hi - lo)


def tone(x, y, sr):
    """x with the body of the voice y, and its hissing consonants no louder than there. The model sings a little thin.

    Vowels and consonants apart: one average over both takes a loud hiss for a bright voice. Few seconds say more about
    their words than about the voice, so they change little.
    """
    freq, found = np.arange(SIZE // 2 + 1) * sr / SIZE, []
    low, high = (freq >= 100) & (freq < 1000), (freq >= 4000) & (freq < 11000)
    spec = librosa.stft(x, n_fft=SIZE, hop_length=HOP)
    for v in (spec, librosa.stft(y, n_fft=SIZE, hop_length=HOP)):
        power = abs(v) ** 2 + 1e-12
        total, hiss = power.sum(0), power[high].sum(0)
        loud = total > np.percentile(total, 95) / 100
        sung, noise = loud & (power[low].sum(0) > 4 * hiss), hiss > power[low].sum(0)
        if sung.sum() < 20:
            return x
        shape = 10 * np.log10(power[:, sung]).mean(1)
        shape = smooth(shape - shape[(freq >= 100) & (freq < 400)].mean(), 1 / 2)
        level = 10 * np.log10(np.median(total[sung]))
        strong = 10 * np.log10(np.percentile(hiss[noise & (hiss > np.percentile(total, 95) / 1e4)], 80)) - level if noise.sum() > 20 else None
        found.append((shape, strong, noise, sung.sum() * HOP / sr))
    (have, sharp, noise, seconds), (want, usual, _, _) = found
    share = seconds / (seconds + 10)
    gain = np.clip(want - have, -5, 5) * share * np.interp(freq, [80, 200, 4000, 6000], [0, 1, 1, 0])
    less = np.clip(sharp - usual, 0, 6) * share if sharp is not None and usual is not None else 0
    soften = np.convolve(noise * 1., np.ones(3) / 3, "same") * less
    down = np.interp(freq, [2500, 4000], [0, 1])
    return librosa.istft(spec * 10 ** ((gain[:, None] - down[:, None] * soften[None]) / 20), hop_length=HOP, length=len(x)).astype(np.float32)


def treble(x, y, sr):
    """x with sound above TOP: the detail of the octave below, as strong as the original usually has it."""
    if sr < 2 * TOP + 4000:
        return x
    freq = np.arange(SIZE // 2 + 1) * sr / SIZE
    voice, was = (librosa.stft(v, n_fft=SIZE, hop_length=HOP) for v in (x, y))
    power = (abs(was) ** 2)
    loud = power.sum(0) > np.percentile(power.sum(0), 95) / 10 ** 2.5
    usual = np.sqrt(smooth(power[:, loud].mean(1), 1 / 6))
    near = (freq >= 8000) & (freq < 11000)
    strength = np.sqrt((abs(voice[near]) ** 2).mean(0)) / np.sqrt(power[near][:, loud].mean())
    first, width = round(TOP / sr * SIZE), round(5600 / sr * SIZE)
    detail = voice[first - width:first]
    even = np.stack([np.convolve(row, np.ones(9) / 9, "same") for row in (abs(detail) ** 2).T]).T
    detail = detail / (np.sqrt(even) + 1e-9)
    voice[first:] = detail[np.arange(len(freq) - first) % width] * strength * usual[first:, None]
    return librosa.istft(voice, hop_length=HOP, length=len(x)).astype(np.float32)


def finish(x, y, sr, old, new):
    """x: the sung voice, y: the original one; both mono at sr and equally long."""
    raw, x = x, tone(x, y, sr)
    low = [librosa.resample(v, orig_sr=sr, target_sr=24000) for v in (x, y)]
    gain = loudness(*low, old, new)
    out = treble(x, y, sr) * 10 ** (np.interp(np.arange(len(x)) / (sr / style.RATE), np.arange(len(gain)) + .5, gain) / 20).astype(np.float32)
    t = np.arange(len(x)) / sr
    for k in new.get("kept", []):
        keep = np.clip(np.minimum(t - k["start"], k["end"] - t) / .03 + 1, 0, 1).astype(np.float32)
        out = out * (1 - keep) + raw * keep
    return out


def main():
    old, new = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    x, sr = sf.read(sys.argv[4], dtype="float32", always_2d=True)
    y, rate = sf.read(sys.argv[3], dtype="float32", always_2d=True)
    y = y.mean(1) if rate == sr else librosa.resample(y.mean(1), orig_sr=rate, target_sr=sr)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    done = np.stack([finish(c, y, sr, old, new) for c in x.T], 1) if len(new.get("kept", [])) else np.repeat(finish(x.mean(1), y, sr, old, new)[:, None], x.shape[1], 1)
    sf.write(sys.argv[5], done, sr, format="WAV", subtype="FLOAT")


if __name__ == "__main__":
    main()
