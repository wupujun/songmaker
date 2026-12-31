"""Join the best take of every segment: first take plus takes with corrected onsets or another random seed.

usage: pick_takes.py timeline.json out take_folder:report_folder [take_folder:report_folder ...]
"""
import json
import shutil
import sys
from pathlib import Path
import numpy as np


def badness(rows, ids):
    """rows: per syllable (onset error, vowel onset error, how clearly the reading is heard). Lower is better."""
    cost = [20 * min(abs(e), .4) ** 2 + 20 * min(abs(v), .4) ** 2 + .25 * max(0, -np.log(max(s, 1e-3) / .04))
            for e, v, s in (rows[i] for i in ids)]
    return sum(cost) / max(1, len(cost))


def choose(starts, segments, reports):
    """Index of the best take for each segment (start, end). The first take wins a tie."""
    picks = []
    for a, b in segments:
        ids = [i for i, t in enumerate(starts) if a - .05 <= t <= b]
        picks.append(int(np.argmin([badness(r, ids) for r in reports])))
    return picks


if __name__ == "__main__":
    song, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]) / "part1"
    pairs = [x.rsplit(":", 1) for x in sys.argv[3:]]
    takes = [Path(a) / "part1" for a, _ in pairs]
    reports = [json.loads((Path(b) / "report.json").read_text(encoding="utf-8"))["each"] for _, b in pairs]
    scores = [json.loads((t / "score.json").read_text(encoding="utf-8")) for t in takes]
    picks = choose([c["start"] for x in song["lines"] for c in x["chars"]], [m["core"] for m in scores[0]], reports)
    shutil.rmtree(out.parent, ignore_errors=True)
    out.mkdir(parents=True)
    for k, n in enumerate(picks):
        name = f"seg{int(scores[0][k]['index']):03}.wav"
        shutil.copy(takes[n] / name, out / name)
    (out / "score.json").write_text(json.dumps([scores[n][k] for k, n in enumerate(picks)], ensure_ascii=False, indent=1), encoding="utf-8")
    print("各段选用", "".join("一二三四五"[n] for n in picks))
