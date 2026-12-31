"""English words + vocal stem -> checked timeline of syllables. One sung line per row, phrases split by punctuation."""
import argparse
import json
import re
import sys
from pathlib import Path
from english import Letters, read



def held(lines, vocals):
    """Where the singer holds on, the score holds on too: no rest between two syllables that are sung as one."""
    import librosa
    import numpy as np
    wav, sr = librosa.load(vocals, sr=22050, mono=True)
    level = 20 * np.log10(librosa.feature.rms(y=wav, frame_length=1024, hop_length=220)[0] + 1e-6)

    def loud(s, e, how):
        return float(how(level[round(s * 100):max(round(s * 100) + 1, round(e * 100))]))
    for x in lines:
        for c, d in zip(x["chars"], x["chars"][1:]):
            if 0 < d["start"] - c["end"] < .3 and loud(c["end"], d["start"], np.min) - loud(c["start"], c["end"], np.median) > -13:
                c["end"] = c["notes"][-1]["end"] = d["start"]
            elif d["start"] - c["end"] >= .3:
                own(c, d, level)


def own(c, d, level, drop=13., most=1.):
    """A voice between two syllables that a pause divides belongs to them: the tail to the first, a run-up to the second."""
    import numpy as np
    a, b = round(c["end"] * 100), round(d["start"] * 100)
    here = level[round(c["start"] * 100):max(round(c["start"] * 100) + 1, a)]
    quiet = np.flatnonzero(level[a:b] <= np.median(here) - drop)
    if not len(quiet):
        return
    tail, run = int(quiet[0]), b - a - 1 - int(quiet[-1])
    if 10 <= tail <= most * 100:
        c["end"] = c["notes"][-1]["end"] = round((a + tail) / 100, 4)
    if 10 <= run <= most * 100:
        d["start"] = d["notes"][0]["start"] = round((b - run) / 100, 4)


def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "vocals", "lyrics", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    book, letter = str(next(a.model.rglob("ds_cmudict*.txt"))), Letters()
    lines, readings, shown = [], [], []
    for row in a.lyrics.read_text(encoding="utf-8").splitlines():
        phrases = [read(p, book) for p in re.split(r"[,.!?;:\n]+", row) if p.strip()]
        if phrases:
            lines.append(["".join(letter(r) for _, rs in p for r in rs) for p in phrases])
            readings += [r for p in phrases for _, rs in p for r in rs]
            shown += [w if k == 0 else "" for p in phrases for w, rs in p for k, _ in enumerate(rs)]
    from auto_timeline import extract
    song = extract(a.model, a.vocals, "", given=(lines, readings))
    held(song["lines"], a.vocals)
    if not song["dropped"] and sum(len(x["chars"]) for x in song["lines"]) == len(shown):
        words = iter(shown)
        for x in song["lines"]:
            for c in x["chars"]:
                c["word"] = next(words)
            x["words"] = " ".join(c["word"] for c in x["chars"] if c["word"])
    a.out.write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
    print("通过" if song["passed"] else "未通过", song["problems"], "去掉的句", song["dropped"])
    for x in song["lines"]:
        print(round(x["start"], 2), round(x["end"], 2), [(c.get("word"), c["pinyin"][3:], round(c["start"], 2), c["score"], [n["midi"] for n in c["notes"]]) for c in x["chars"]])
    sys.exit(0 if song["passed"] else 2)


if __name__ == "__main__":
    main()
