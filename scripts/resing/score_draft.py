"""Lock what a guide sang into a score: tempo grid, key, chords, every line in beats, missing lines borrowed.

usage: run.py score_draft <timeline.json> <lyrics.txt> <vocals.wav> <backing.wav> <out.json> --bpm --key [--middle]
"""
import argparse
import json
import re
from pathlib import Path
import librosa
import numpy as np
import score_notes as sn


def grid(y, sr, bpm):
    """(bpm, time of beat 0, how clear the beat is) of a recording made to a steady tempo near `bpm`."""
    o = librosa.onset.onset_strength(y=y, sr=sr)
    t, frames = len(y) / sr - .5, np.arange(len(o))

    def fit(b, p):
        return float(np.interp(np.arange(p, t, 60 / b) * sr / 512, frames, o).mean())
    phases = lambda b: np.arange(0, 60 / b, .02)
    exact = max((fit(bpm, p), bpm, p) for p in phases(bpm))
    best = max((fit(b, p), b, p) for b in np.arange(bpm * .98, bpm * 1.02, .1) for p in np.arange(0, 60 / b, .04))
    best = max((fit(b, p), b, p) for b in np.arange(best[1] - .1, best[1] + .101, .02) for p in np.arange(max(0, best[2] - .06), best[2] + .06, .02))
    got = exact if exact[0] >= .95 * best[0] else best
    return float(got[1]), float(got[2]), got[0] / (float(o.mean()) + 1e-9)


class Harmony:
    def __init__(self, y, sr, key):
        h = librosa.effects.harmonic(y)
        self.full = librosa.feature.chroma_cqt(y=h, sr=sr)
        self.low = librosa.feature.chroma_cqt(y=h, sr=sr, fmin=librosa.note_to_hz("C1"), n_octaves=3)
        n = min(self.full.shape[1], self.low.shape[1])
        self.full, self.low, self.t, self.key = self.full[:, :n], self.low[:, :n], librosa.frames_to_time(np.arange(n), sr=sr), key

    def part(self, x, a, b):
        m = (self.t >= a) & (self.t < b)
        v = x[:, m].mean(1) if m.any() else np.ones(12)
        return v / (np.linalg.norm(v) + 1e-9)

    def chord(self, a, b):
        x, z = self.part(self.full, a, b), self.part(self.low, a, b)

        def fit(root, third):
            return (x[root] + x[(root + third) % 12] + x[(root + 7) % 12]) / 3 ** .5 + .4 * z[root] / (z.max() + 1e-9)
        plain = [((r + self.key) % 12, 4) for r in (0, 5, 7)] + [((r + self.key) % 12, 3) for r in (9, 2, 4)]
        root, third = max(plain, key=lambda k: fit(*k))
        return sn.NAMES[root] + ("m" if third == 3 else "")

    def first(self, start, beat, end):
        """Which beat of four starts a bar: harmony changes most there."""
        def change(k):
            times = np.arange(start + beat * (k + 4), end - 2 * beat, 4 * beat)
            return np.mean([1 - self.part(self.low, t - 2 * beat, t) @ self.part(self.low, t, t + 2 * beat) for t in times]) if len(times) else 0
        return max(range(4), key=change)


def main():
    ap = argparse.ArgumentParser()
    for n in ("timeline", "lyrics", "vocals", "backing", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--key", type=int)
    ap.add_argument("--middle", type=float, default=0)
    a = ap.parse_args()
    song = json.loads(a.timeline.read_text(encoding="utf-8"))
    texts, sections, part = [], [], 0
    for row in a.lyrics.read_text(encoding="utf-8").splitlines():
        if row.strip().startswith("["):
            part += 1
        elif row.strip():
            texts.append(row.strip())
            sections.append(part)
    song["lines"] = sn.handback(sn.twin(song["lines"]))
    lines, sung = {}, iter(song["lines"])
    bad = {p["line"] for p in song["problems"] if isinstance(p.get("line"), int)} if not song["passed"] else set()
    for i, text in enumerate(texts):
        if i in song.get("dropped", []):
            continue
        x = next(sung, None)
        if x is None or re.sub(r"\s", "", x["text"]) != text:
            raise ValueError("听出来的句子和歌词对不上，请换一个初版。")
        if song["lines"].index(x) not in bad and (x["end"] - x["start"]) / len(text) >= sn.FAST:
            lines[i] = sn.settle(x)
    if len(lines) < max(2, len(texts) / 3):
        raise ValueError("这个初版唱清的句子太少，锁不住谱子，请换一个初版。")
    y, sr = librosa.load(a.backing, sr=22050)
    key = sn.key_of(lines.values(), a.key)
    bpm, start, clear = grid(y, sr, a.bpm)
    beat, h = 60 / bpm, Harmony(y, sr, key)
    first = h.first(start, beat, len(y) / sr)
    zero, total = start + first * beat, int((len(y) / sr - start) / beat) - first - 2  # beat 0 is now the start of bar 1
    chords = [h.chord(zero + i * 4 * beat, zero + (i + 1) * 4 * beat) for i in range(max(1, int((len(y) / sr - zero) / (4 * beat))))]
    step = .25 if beat >= .45 else .5
    sheet = dict(zip(lines, sn.quantise(list(lines.values()), zero, beat, step)))
    sung_at = {i: [(c["start"], c["end"], c["start"] - zero - t * beat) for c, t in zip(lines[i]["chars"], sn.onsets(x["cells"], x["start"]))] for i, x in sheet.items()}
    left = sn.borrow(sheet, texts, sections, total, lambda t: chords[min(len(chords) - 1, max(0, int(t // 4)))], step, beat)
    shift = sn.octave(sheet, a.middle)
    out = []
    for i in sorted(sheet):
        cells = [(c, [(m + shift, s) for m, s in row] if c else row) for c, row in sheet[i]["cells"]]
        notes, beats = sn.write(cells, key)
        ways = dict(guide=[[round(v, 4) for v in g] + [shift] for g in sung_at[i]]) if i in sung_at else dict(like=sorted(sheet).index(sheet[i]["donor"]))
        out.append(dict(ways, start=sheet[i]["start"], words=texts[i], notes=notes, beats=beats, source=sheet[i].get("source", "")))
    a.out.write_text(json.dumps(dict(key=sn.NAMES[key], bpm=round(bpm, 2), zero=round(zero, 4), chords=chords, clear=round(clear, 2), lines=out,
                                     left=[texts[i] for i in left]), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"1={sn.NAMES[key]}，{bpm:.2f} BPM，拍点清晰度 {clear:.1f}，{len(out)} 句，补 {sum(bool(x['source']) for x in out)} 句，放不下 {len(left)} 句")


if __name__ == "__main__":
    main()
