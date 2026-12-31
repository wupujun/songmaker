"""Second look at the lines a whole song's timeline left in the original voice.

A line that failed in the middle of a song makes the voice switch twice, and that is what listeners notice.
Each such line is aligned again on a short clip with its neighbours; if that fails, an identical line that
passed lends its timing and notes. What still fails stays original.

usage: fill_gaps.py model vocals.wav words.txt timeline.json zh|en
A timeline that does not exist yet is made clip by clip from a rough pass over the whole song: every clip is
short, so long songs with many repeats do not take minutes.
"""
import functools
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

NEAR, PAD = 2, .3  # neighbouring lines on each side, seconds around the clip


def shifted(line, by):
    """The same line moved in time."""
    move = lambda x: dict(x, **{k: round(x[k] + by, 4) for k in ("start", "end", "vowel", "beat") if x.get(k) is not None})
    return dict(move(line), chars=[dict(move(c), notes=[move(n) for n in c["notes"]]) for c in line["chars"]])


def lend(twin, start, end, most=.12):
    """An identical line put into start..end, or None if it was sung at another speed."""
    size = twin["end"] - twin["start"]
    if not 1 - most <= (end - start) / size <= 1 + most:
        return None
    out = shifted(twin, start - twin["start"])
    return dict(out, lent=True)


def groups(missing, total):
    """Runs of missing lines with their neighbours: [(first, last, [missing])]."""
    out = []
    for n in sorted(missing):
        if out and n <= out[-1][2][-1] + 1:
            out[-1][2].append(n)
        else:
            out.append([0, 0, [n]])
    return [(max(0, m[0] - NEAR), min(total - 1, m[-1] + NEAR), m) for _, _, m in out]


def place(song, found, total):
    """Put the found lines {number: line} back and take their passages out of the original voice."""
    old = [n for n in range(total) if n not in song["dropped"]]
    rows = dict(zip(old, song["lines"])) | found
    order = sorted(rows)
    lines = [rows[n] for n in order]
    kept = [k for k in song["kept"] if not any(min(k["end"], x["end"]) - max(k["start"], x["start"]) > .5 * (k["end"] - k["start"])
                                               for x in found.values())]
    return dict(song, lines=lines, kept=kept, dropped=[n for n in song["dropped"] if n not in found])


def pieces(spots, most=30., pause=.6):
    """Cut a song into clips of whole lines: [(first, last)]. spots: rough (start, end) of every line.

    A clip ends at the longest pause once it is half full; one never grows past `most` seconds if it can help it.
    """
    out, first = [], 0
    while first < len(spots):
        last = first
        while last + 1 < len(spots) and spots[last + 1][1] - spots[first][0] <= most:
            last += 1
        if last + 1 < len(spots):
            cuts = [n for n in range(first, last + 1) if spots[n][1] - spots[first][0] >= most / 2] or [last]
            last = max(cuts, key=lambda n: min(spots[n + 1][0] - spots[n][1], pause * 4) + .001 * n)
        out.append((first, last))
        first = last + 1
    return out


def unsung(voiced, lines, a, b):
    """Seconds between a and b with a voice but no syllable; stretches under .4 s (tails, breaths) do not count."""
    free = voiced[round(a / .01):round(b / .01)].copy()
    for x in lines:
        for c in x["chars"]:
            free[max(0, round((c["start"] - a) / .01)):max(0, round((c["end"] - a) / .01))] = False
    edge = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    return sum(e - s for s, e in zip(edge[::2], edge[1::2]) if e - s >= 40) * .01


def pauses(voiced, a, b, least=.25):
    """Middles of the silences between a and b, longest first."""
    quiet = ~voiced[round(a / .01):round(b / .01)]
    edge = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [a + (s + e) * .005 for s, e in sorted(zip(edge[::2], edge[1::2]), key=lambda x: x[0] - x[1])
            if e - s >= least / .01 and s and e < len(quiet)]


def squeezed(rows, voiced, alone, least=1.):
    """Lines pressed into part of their time, so that singing inside them has no words: aligned again one by one.

    rows: {number: line}. alone(n, a, b): line n aligned by itself there, or None.
    Each is tried together with a neighbour, cut at the silences between them; the cut that leaves the least
    singing without words wins. Returns {number: line} of what got better.
    """
    better = {}
    now = lambda n: better.get(n) or rows.get(n)
    for n in sorted(rows):
        if unsung(voiced, [now(n)], now(n)["start"], now(n)["end"]) < least:
            continue
        best = None
        for lo in (n, n - 1):
            pair = now(lo), now(lo + 1)
            if not all(pair):
                continue
            a = now(lo - 1)["end"] if now(lo - 1) else max(0., pair[0]["start"] - .3)
            b = now(lo + 2)["start"] if now(lo + 2) else min(len(voiced) * .01, pair[1]["end"] + .3)
            best = best or (unsung(voiced, pair, a, b) - .5, {})
            for t in pauses(voiced, a, b)[:4]:
                if min((t - a) / len(pair[0]["chars"]), (b - t) / len(pair[1]["chars"])) < .12:
                    continue
                got = alone(lo, a, t), alone(lo + 1, t, b)
                if all(got):
                    left = unsung(voiced, got, a, b)
                    if left < best[0]:
                        best = left, {lo: got[0], lo + 1: got[1]}
        if best:
            better |= best[1]
    return better


def main():
    import librosa
    import soundfile as sf
    import auto_timeline as au
    import align_core as core
    from english import Letters, read
    model, vocals, words, path, tongue = sys.argv[1:6]
    fresh = not Path(path).exists()
    au.Aligner = functools.lru_cache(1)(au.Aligner)
    if tongue == "en":
        book, letter, units = str(next(Path(model).rglob("ds_cmudict*.txt"))), Letters(), []
        for row in Path(words).read_text(encoding="utf-8").splitlines():
            ps = [[r for _, rs in read(p, book) for r in rs] for p in re.split(r"[,.!?;:\n]+", row) if p.strip()]
            if ps:
                units.append((["".join(letter(r) for r in p) for p in ps], [r for p in ps for r in p]))
    else:
        units = [(p, None) for p in core.sung_lines(Path(words).read_text(encoding="utf-8"))[0]]
    total = len(units)
    song = dict(passed=True, problems=[], kept=[], lines=[], dropped=list(range(total))) if fresh else json.loads(Path(path).read_text(encoding="utf-8"))
    if total != len(song["lines"]) + len(song["dropped"]):
        raise SystemExit("歌词行数和时间轴对不上。")
    left = [n for n in range(total) if n not in song["dropped"]]
    at = {n: (x["start"], x["end"]) for n, x in zip(left, song["lines"])}
    passed = dict(zip(left, song["lines"]))
    key = lambda n: json.dumps(units[n], ensure_ascii=False)
    spots = {}
    for k in song["kept"]:
        for n in song["dropped"]:
            if n not in spots and k.get("text") == " ".join(units[n][0]) and k["start"] >= max([b for m, (_, b) in at.items() if m < n], default=0) - .3:
                spots[n] = (k["start"], k["end"])
                break
    wav, sr = librosa.load(vocals, sr=24000)
    size, found = len(wav) / sr, {}
    if fresh:
        aligner = au.Aligner(Path(model))
        rough, _ = aligner.align([u[0] for u in units], *aligner.posteriors(librosa.resample(wav, orig_sr=sr, target_sr=aligner.sr)),
                                 readings=sum((u[1] for u in units), []) if tongue == "en" else None)
        i = 0
        for n, u in enumerate(units):
            k = len("".join(u[0]))
            spots[n], i = (rough[i]["start"], rough[i + k - 1]["end"]), i + k
    todo = [(a, b, list(range(a, b + 1))) for a, b in pieces([spots[n] for n in range(total)])] if fresh else groups(song["dropped"], total)
    for lo, hi, missing in todo:
        rows = [n for n in range(lo, hi + 1)]
        known = [at.get(n) or spots.get(n) for n in rows]
        if any(k is None for k in known):
            continue
        a, b = max(0, min(k[0] for k in known) - PAD), min(size, max(k[1] for k in known) + PAD)
        with tempfile.TemporaryDirectory() as t:
            clip = Path(t) / "clip.wav"
            sf.write(clip, wav[round(a * sr):round(b * sr)], sr, subtype="FLOAT")
            try:
                got = au.extract(model, clip, "\n".join(" ".join(units[n][0]) for n in rows), log=lambda *x: None,
                                 given=([units[n][0] for n in rows], sum((units[n][1] for n in rows), [])) if tongue == "en" else None)
            except ValueError as e:
                print("第", [n + 1 for n in missing], "句重试出错", e)
                continue
        if fresh:
            song["kept"] += [dict(k, start=round(k["start"] + a, 4), end=round(k["end"] + a, 4)) for k in got["kept"]]
        ok = [n for i, n in enumerate(rows) if i not in got["dropped"]] if got["passed"] else []
        for n, x in zip(ok, got["lines"]):
            before = found.get(n - 1) or passed.get(n - 1)
            after = passed.get(n + 1)
            y = shifted(x, a)
            if n in missing and not (before and y["start"] < before["end"] - .02) and not (after and y["end"] > after["start"] + .02):
                found[n] = y
        print("第", [n + 1 for n in missing], f"句 {a:.1f}–{b:.1f} 秒，单独重试成功", [n + 1 for n in missing if n in found], flush=True)
    def alone(n, a, b):
        if b - a < .1 * len("".join(units[n][0])):
            return None
        with tempfile.TemporaryDirectory() as t:
            clip = Path(t) / "clip.wav"
            sf.write(clip, wav[round(a * sr):round(b * sr)], sr, subtype="FLOAT")
            try:
                got = au.extract(model, clip, " ".join(units[n][0]), log=lambda *x: None,
                                 given=([units[n][0]], units[n][1]) if tongue == "en" else None)
            except ValueError:
                return None
        return shifted(got["lines"][0], a) if got["passed"] and len(got["lines"]) == 1 else None
    # still missing: alone, in exactly the room its neighbours leave, then without the breath before and after it
    for n in [n for n in song["dropped"] if n not in found]:
        before, after = found.get(n - 1) or passed.get(n - 1), found.get(n + 1) or passed.get(n + 1)
        if (n and not before) or (n + 1 < total and not after):
            continue
        a, b = before["end"] if before else 0., after["start"] if after else size
        voiced = core.voiced_mask(librosa.resample(wav[round(a * sr):round(b * sr)], orig_sr=sr, target_sr=44100), 44100)
        loud = np.flatnonzero(np.convolve(voiced, np.ones(5), "valid") == 5) * .01  # 50 ms at least: a click is not a voice
        for lo, hi in [(a, b)] + ([(max(a, a + loud[0] - .02), min(b, a + loud[-1] + .1))] if len(loud) else []):
            line = alone(n, lo, hi)
            if line:
                found[n] = line
                print("第", n + 1, f"句在前后两句之间 {lo:.1f}–{hi:.1f} 秒单独对上", flush=True)
                break
    passed |= found
    for n in song["dropped"]:
        if n in found or n not in spots:
            continue
        twins = [x for m, x in passed.items() if key(m) == key(n)]
        best = next((y for y in (lend(x, *spots[n]) for x in twins) if y), None)
        if best:
            found[n] = best
            print("第", n + 1, "句沿用同一句歌词的时间和音高", flush=True)
    song = place(song, found, total)
    rows = dict(zip([n for n in range(total) if n not in song["dropped"]], song["lines"]))
    everywhere = core.voiced_mask(librosa.resample(wav, orig_sr=sr, target_sr=44100), 44100)
    better = squeezed(rows, everywhere, alone)
    if better:
        print("被挤在一起、重新对过的句子", [n + 1 for n in sorted(better)])
        song["lines"] = [better.get(n, x) for n, x in rows.items()]
    song["passed"] = len(song["lines"]) >= total / 2
    if tongue == "en":
        from en_timeline import held
        held(song["lines"], vocals)
    # A line that found no place left nothing behind: its singing was neither sung again nor kept, and the song fell silent.
    firsts = np.cumsum([0] + [len(x["chars"]) for x in song["lines"]]).tolist()
    for a, b in core.unclaimed(everywhere, 100, [(x["start"], x["end"]) for x in song["lines"] + song["kept"]]):
        song["kept"].append(dict(before=firsts[sum(x["start"] < a for x in song["lines"])], start=a, end=b, why="歌词不符"))
        print(f"没有字的人声留原声 {a:.1f}–{b:.1f} 秒")
    song["kept"].sort(key=lambda k: k["start"])
    bare = [(round(x["start"], 1), round(x["end"], 1)) for x in song["lines"] if unsung(everywhere, [x], x["start"], x["end"]) >= 1]
    print("句子里仍有一秒以上人声没有字", bare)
    print("补回", len(found), "句，仍留原声", [n + 1 for n in song["dropped"]])
    Path(path).write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
