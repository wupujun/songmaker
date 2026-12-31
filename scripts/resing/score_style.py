"""How a guide sang each character of a score: when it really starts and stops, its pitch curve and its loudness.

A character may carry `real`: {start, end, f0, db}. f0 (cents above MIDI 0, 0 where there is no pitch) and db are
curves at 50 frames a second from its start to the start of the next character. The score itself stays on the beat
grid; the curves are what is sung. All numbers are measured, none is tuned to a singer. Only numpy, except `ears`.
"""
import numpy as np

RATE = 50
OFF, QUIET, TAIL = 22., 26., .3  # dB below a line's loud part where a syllable has ended / has no pitch; seconds after a line


def level(x, sr):
    hop = sr // RATE
    n = len(x) // hop
    e = 10 * np.log10((np.asarray(x[:n * hop]).reshape(n, hop) ** 2).mean(1) + 1e-9)
    k = np.hanning(7)[1:-1]
    return np.convolve(np.pad(e, 2, mode="edge"), k / k.sum(), "valid") if n > 5 else e


def ears(device="cuda"):
    """Pitch in cents at 50 frames a second of a 24 kHz sound; runs in the SoulX-Singer folder."""
    from preprocess.tools.note_transcription.modules.pe.rmvpe import RMVPE
    pe = RMVPE("pretrained_models/SoulX-Singer-Preprocess/rosvot/rmvpe/model.pt", device=device)

    def pitch(x):
        n = len(x) // 480
        f = pe.get_pitch(x, 24000, 480, n, fmin=60, fmax=1100)
        f = np.asarray(f[0] if isinstance(f, tuple) else f).reshape(-1)[:n]
        return cents(np.where(np.isfinite(f), f, 0))
    return pitch


def cents(hz):
    return np.where(hz > 0, 6900 + 1200 * np.log2(np.maximum(hz, 1) / 440), 0.)


def hertz(c):
    return np.where(c > 0, 440 * 2 ** ((np.asarray(c, float) - 6900) / 1200), 0.)


def frame(t):
    return int(round(t * RATE))


def release(times, db):
    """[(start, end)] of a line with each end where the voice stops, not where the reverb does; and the loud level."""
    a, b = frame(times[0][0]), frame(times[-1][1])
    peak = float(np.percentile(db[a:max(b, a + 1)], 90))
    out = []
    for s, e in times:
        on = np.flatnonzero(db[frame(s):frame(e)] > peak - OFF)
        out.append((s, max(s + .1, min(e, (frame(s) + on[-1] + 1) / RATE)) if len(on) else e))
    return out, peak


def measure(chars, guide, f0, db):
    """Fill `real` for the characters of one line. guide: for each of them [start, end, lead, bend]: where the guide sang it,
    how many seconds after its place on the grid, and semitones from the guide to the score."""
    ends, peak = release([g[:2] for g in guide], db)
    for k, (c, (s, _, lead, bend), (_, e)) in enumerate(zip(chars, guide, ends)):
        stop = guide[k + 1][0] if k + 1 < len(guide) else e + TAIL
        a, b = frame(s), max(frame(s) + 3, frame(stop))
        f, d = f0[a:b].copy(), db[a:b].copy()
        f[(d < peak - QUIET) | (f <= 0)] = 0
        f[f > 0] += bend * 100
        c["real"] = dict(start=round(c["start"] + lead, 4), end=round(c["start"] + lead + e - s, 4), f0=[int(round(x)) for x in f], db=[round(float(x), 1) for x in d])


def stretch(row, n, pitch=False):
    row = np.asarray(row, float)
    if len(row) == n:
        return row
    at = (np.arange(n) + .5) * len(row) / n - .5
    if not pitch:
        return np.interp(at, np.arange(len(row)), row)
    near = np.clip(np.rint(at).astype(int), 0, len(row) - 1)
    on = np.flatnonzero(row > 0)
    return np.where(row[near] > 0, np.interp(at, on, row[on]), 0) if len(on) else np.zeros(n)


def carry(old, new):
    """Give the edited characters the way the old ones were sung. A curve moves only where its note moves."""
    if len(old) != len(new) or not all("real" in c for c in old):
        return False
    for c, d in zip(old, new):
        r, scale = c["real"], (d["end"] - d["start"]) / (c["end"] - c["start"])
        voice, whole = max(1, frame(r["end"] - r["start"])), len(r["f0"])
        length = max(.1, (r["end"] - r["start"]) * scale)
        start = d["start"] + r["start"] - c["start"]
        size = max(3, frame(length)) + max(0, whole - voice)
        f = np.concatenate([stretch(r["f0"][:voice], size - max(0, whole - voice), True), r["f0"][voice:]])
        db = np.concatenate([stretch(r["db"][:voice], size - max(0, whole - voice)), r["db"][voice:]])
        a, b = [n["midi"] for n in c["notes"]], [n["midi"] for n in d["notes"]]
        if a != b:
            at = np.arange(len(f)) / max(1, frame(length)) * (d["end"] - d["start"]) + d["start"]
            which = np.clip(np.searchsorted([n["start"] for n in d["notes"]], at, "right") - 1, 0, len(b) - 1)
            if len(a) == len(b):
                by = (np.asarray(b) - np.asarray(a))[which] * 100.
            else:  # another number of notes: the new notes, with what is left of the old curve around its own notes
                old_at = np.arange(len(f)) / max(1, frame(length)) * (c["end"] - c["start"]) + c["start"]
                was = np.asarray(a)[np.clip(np.searchsorted([n["start"] for n in c["notes"]], old_at, "right") - 1, 0, len(a) - 1)]
                f = np.where(f > 0, np.clip(f - was * 100, -60, 60) + was * 100, 0)
                by = (np.asarray(b)[which] - was) * 100.
            k = np.hanning(7)[1:-1]
            by = np.convolve(np.pad(by, 2, mode="edge"), k / k.sum(), "valid")
            f = np.where(f > 0, f + by, 0)
        d["real"] = dict(start=round(start, 4), end=round(start + length, 4), f0=[int(round(x)) for x in f], db=[round(float(x), 1) for x in db])
    for c, d in zip(new, new[1:]):  # a curve stops where the next character starts
        n = max(3, frame(d["real"]["start"] - c["real"]["start"]))
        c["real"].update(end=min(c["real"]["end"], d["real"]["start"]), f0=c["real"]["f0"][:n], db=c["real"]["db"][:n])
    return True


def sung(line):
    """The line with the times it is really sung at, for the singing model."""
    out = []
    for c in line["chars"]:
        r = c.get("real")
        if r:
            scale = (r["end"] - r["start"]) / (c["end"] - c["start"])
            to = lambda t: round(r["start"] + (t - c["start"]) * scale, 4)
            c = dict(c, start=r["start"], end=r["end"], notes=[dict(n, start=to(n["start"]), end=to(n["end"])) for n in c["notes"]])
        out.append(c)
    return dict(line, chars=out, start=out[0]["start"], end=out[-1]["end"])


def curves(lines, seconds):
    """(f0 in cents, loudness in dB) of the whole song; lines without curves get their plain notes."""
    n = frame(seconds) + RATE
    f, db = np.zeros(n), np.full(n, -80.)
    for c in (c for x in lines for c in x["chars"]):
        if "real" in c:
            a = max(0, frame(c["real"]["start"]))
            m = min(len(c["real"]["f0"]), n - a)
            f[a:a + m], db[a:a + m] = c["real"]["f0"][:m], c["real"]["db"][:m]
        else:
            for x in c["notes"]:
                f[frame(x["start"]):frame(x["end"])] = x["midi"] * 100
    return f, db


def follow(x, sr, want):
    """x with the rise and fall of `want` (dB at 50 frames a second)."""
    have = level(x, sr)
    n = min(len(have), len(want))
    have, want = have[:n], np.asarray(want[:n])
    peak = np.percentile(want, 90)
    loud = want > peak - 20
    if n < 5 or not loud.any():
        return x
    base = float(np.median((want - have)[loud]))
    off = want - have - base
    gain = base + np.where(want > peak - OFF, np.clip(off, -7, 7), np.clip(off, -25, 0))
    k = np.hanning(7)[1:-1]
    gain = np.convolve(np.pad(gain, 2, mode="edge"), k / k.sum(), "valid")
    return x * 10 ** (np.interp(np.arange(len(x)) / (sr / RATE), np.arange(n) + .5, gain) / 20).astype(np.float32)
