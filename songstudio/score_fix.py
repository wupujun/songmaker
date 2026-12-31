"""Is every line of a first draft really sung, once? And sing again only the stretch where it is not.

look() listens to a draft and compares with the words. mend() gives the bad stretch the time its words need, whole
bars cut or added, lets the composer repaint only that stretch, and keeps what sings every line exactly once. The
rest of the draft stays as it is. Everything comes from the song itself: its bar, and how many bars its own lines take.
"""
import importlib.util
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import resing, tianci
from .config import ROOT
from .util import FFMPEG

SR = 44100
BOTH = 9000  # MB of free memory for listening and aligning at the same time
HEARD, BLUR = .6, .3  # share of a line's sounds: sung, and sung but unclear
TRIES, ROUNDS, KEEP = 4, 2, 3
SHORT = 3  # characters of a line that takes half the time of the others


def _notes():
    spec = importlib.util.spec_from_file_location("score_notes", ROOT / "scripts/resing/score_notes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ───── words ─────
def lazy_pinyin(text):
    return tianci._pypinyin().lazy_pinyin(text)


def alike(a, b):
    """1 the same sound, .5 a sound the listener often takes for it."""
    if a == b:
        return 1.
    cut = lambda s: next(((s[:n], s[n:]) for n in (2, 1) if s[:n] in ("zh", "ch", "sh") or n == 1 and s[0] not in "aeo"), ("", s))
    (x, u), (y, v) = cut(a), cut(b)
    plain = lambda f: f.replace("ng", "n")
    return .5 if plain(u) == plain(v) or x and x == y and u[:1] == v[:1] else 0.


def compare(lines, heard):
    """(share of each line that was heard, [(line before, text index)] of lines heard again). heard: phrases in order."""
    want = [(p, i) for i, x in enumerate(lines) for p in lazy_pinyin(x)]
    have = [p for x in heard for p in (lazy_pinyin(resing_words(x)) if resing_words(x) else [])]
    n, m = len(want), len(have)
    s = np.zeros((n + 1, m + 1))
    s[:, 0], s[0] = -.6 * np.arange(n + 1), -.6 * np.arange(m + 1)
    pair = np.array([[alike(p, q) for q in have] for p, _ in want]).reshape(n, m)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s[i, j] = max(s[i - 1, j - 1] + (2 * pair[i - 1, j - 1] - .8), s[i - 1, j] - .6, s[i, j - 1] - .6)
    got, home, i, j = [0.] * len(lines), [None] * m, n, m
    while i or j:
        if i and j and abs(s[i, j] - (s[i - 1, j - 1] + 2 * pair[i - 1, j - 1] - .8)) < 1e-9:
            got[want[i - 1][1]] += pair[i - 1, j - 1]
            home[j - 1] = want[i - 1][1] if pair[i - 1, j - 1] else None
            i, j = i - 1, j - 1
        elif i and abs(s[i, j] - (s[i - 1, j] - .6)) < 1e-9:
            i -= 1
        else:
            j -= 1
    share, again = [g / len(lazy_pinyin(x)) for g, x in zip(got, lines)], []
    for x in dict.fromkeys(lines):  # the same words at a place where no line has them
        p, k = lazy_pinyin(x), 0
        if len(p) < 3:
            continue
        while k + len(p) <= m:
            if sum(map(alike, p, have[k:k + len(p)])) / len(p) < .75:
                k += 1
                continue
            if sum(h is not None and lines[h] == x for h in home[k:k + len(p)]) < len(p) / 2:
                again.append((max((h for h in home[:k] if h is not None), default=lines.index(x)), lines.index(x)))
            k += len(p)
    return share, sorted(again)


def resing_words(text):
    return "".join(c for c in text if "一" <= c <= "鿿")


# ───── listening ─────
def look(source, lyrics, bpm, work, log, room, tell):
    """{ok, lines: [{text, start, end, state}], again, problems}. state: '' sung, 'blur', 'lost'. Kept in work/look.json."""
    kept = work / "look.json"
    if kept.exists():
        return json.loads(kept.read_text(encoding="utf-8"))
    work.mkdir(parents=True, exist_ok=True)
    tell("分开人声和伴奏")
    with room():
        vocals, _ = resing.stems(Path(source).resolve(), work.resolve())
    tell("听写核对每一句")
    with ThreadPoolExecutor(1) as pool:  # the timeline needs no graphics card, but about 5 GB of memory
        job = (resing.timeline, vocals, resing.tidy(lyrics), work.resolve(), log, "guide_timeline")
        with room():  # may have moved a model into memory
            timed = pool.submit(*job) if resing.free_memory() > BOTH else None
            heard = resing.hear(vocals, work, log)
        timed = timed or pool.submit(*job)
        song = json.loads(Path(timed.result()).read_text(encoding="utf-8"))
    texts, rows = words(lyrics), [r for w in heard for r in w["rows"]]
    out = judge(texts, song, rows, bpm)
    lines = out["lines"]
    share = compare(texts, rows)[0]
    for first, last in runs([r["start"] is None and share[i] >= HEARD for i, r in enumerate(lines)]):
        a = lines[first - 1]["end"] if first else 0.
        b = lines[last + 1]["start"] if last + 1 < len(lines) else None
        if a is not None and (b is not None or last + 1 == len(lines)):
            tell("单独对齐听到了但没定准时间的句子")
            song = alone(song, texts, first, last, vocals, a, b, work, log)
    out = judge(texts, song, rows, bpm)
    (work / "line.json").write_text(json.dumps(song, ensure_ascii=False), encoding="utf-8")
    kept.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def runs(flags):
    """[[first, last]] of the stretches that are true."""
    out = []
    for i, f in enumerate(flags):
        if f and out and out[-1][1] == i - 1:
            out[-1][1] = i
        elif f:
            out.append([i, i])
    return out


def alone(song, texts, first, last, vocals, a, b, work, log):
    """The timeline with lines first–last aligned again, only with the sound between their neighbours."""
    x, sr = sf.read(vocals, dtype="float32", always_2d=True, start=int(a * SR), stop=int(b * SR) if b else None)
    part = work / f"alone{first}"
    part.mkdir(exist_ok=True)
    sf.write(part / "vocals.wav", x, sr)
    try:
        got = json.loads(Path(resing.timeline(part / "vocals.wav", "\n".join(texts[first:last + 1]), part.resolve(), log, "guide_timeline")).read_text(encoding="utf-8"))
    except ValueError:
        return song
    if not got["passed"] or got.get("dropped") or len(got["lines"]) != last - first + 1:
        return song
    move = lambda d: dict(d, start=d["start"] + a, end=d["end"] + a)
    fresh = [dict(move(l), chars=[dict(move(c), notes=[move(n) for n in c["notes"]]) for c in l["chars"]]) for l in got["lines"]]
    dropped, old = song.get("dropped", []), iter(enumerate(song["lines"]))
    lines, at = [], {}
    for i in range(len(texts)):
        k, l = (None, None) if i in dropped else next(old, (None, None))
        if first <= i <= last:
            l, k = fresh[i - first], None
        if l is not None:
            if k is not None:
                at[k] = len(lines)
            lines.append(l)
    problems = [dict(p, line=at[p["line"]]) if isinstance(p.get("line"), int) else p for p in song["problems"] if not isinstance(p.get("line"), int) or p["line"] in at]
    return dict(song, lines=lines, dropped=[i for i in dropped if not first <= i <= last], problems=problems, passed=song["passed"] or not problems)


def words(lyrics):
    return [r.strip() for r in lyrics.splitlines() if r.strip() and not r.startswith("[")]


def judge(texts, song, heard, bpm):
    share, again = compare(texts, heard)
    sn, rows = _notes(), []
    bad = {p["line"] for p in song["problems"] if isinstance(p.get("line"), int)} if not song["passed"] else set()
    sung = iter(enumerate(sn.handback(sn.twin(song["lines"]))))
    for i, text in enumerate(texts):
        k, x = (None, None) if i in song.get("dropped", []) else next(sung, (None, None))
        timed = x is not None and k not in bad and (x["end"] - x["start"]) / len(text) >= sn.FAST
        state = "lost" if share[i] < BLUR else "blur" if share[i] < HEARD or not timed else ""
        rows.append(dict(text=text, start=x["start"] if timed else None, end=x["end"] if timed else None, state=state))
    for after, _ in again:  # the stretch right after a line is sung over again
        if after + 1 < len(rows):
            rows[after + 1]["over"] = True
        elif rows:
            rows[after]["over"] = True
    return dict(ok=not again and not any(r["state"] for r in rows), lines=rows, again=[texts[i] for _, i in again], bpm=bpm)


def clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def near(rows, i):
    """Where line i is, or would be."""
    if rows[i]["start"] is not None:
        return rows[i]["start"]
    before = next((r["end"] for r in reversed(rows[:i]) if r["end"] is not None), 0.)
    return before + .5


def tellings(found):
    rows = found["lines"]
    if found["ok"]:
        return f"{len(rows)} 句全部唱到，各唱一遍"
    said = []
    for state, name in (("lost", "漏唱"), ("blur", "唱得含糊")):
        bad = [f"{clock(near(rows, i))} {r['text']}" for i, r in enumerate(rows) if r["state"] == state]
        if bad:
            said.append(f"{name} {len(bad)} 句（{'，'.join(bad)}）")
    if found["again"]:
        said.append(f"多唱了 {len(found['again'])} 遍（{'，'.join(dict.fromkeys(found['again']))}）")
    return "；".join(said)


# ───── time ─────
def per_line(rows, bar):
    """Bars that an ordinary line of this song takes, from the lines that are fine."""
    steps = [(b["start"] - a["start"]) / bar for a, b in zip(rows, rows[1:])
             if not (a["state"] or b["state"] or b.get("over")) and a["start"] is not None and b["start"] is not None and len(a["text"]) > SHORT]
    return min(4., max(.5, round(float(np.median(steps)) * 2) / 2)) if steps else 1.


def need(text, unit):
    return unit * (.5 if len(text) <= SHORT else 1 if len(text) <= 9 else 1.5)


def seconds(rows, bpm):
    """Length of a song that holds the words and no more: too much time makes the composer hum or repeat."""
    beat = 60 / bpm
    beats = sum(max(2 if len(r) <= SHORT else 4, len(r) * .4 / beat) for r in rows if not r.startswith("["))
    parts = sum(r.startswith("[") and r not in ("[Intro]", "[Outro]") for r in rows)
    return int(min(300, max(60, round((beats * 1.15 + 4 * parts + 32) * beat / 5) * 5)))


def stretches(found):
    """[(first bad line, last bad line)]."""
    return runs([bool(r["state"] or r.get("over")) for r in found["lines"]])


# ───── sound ─────
def load(path):
    tmp = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"], check=True, capture_output=True)
    return np.frombuffer(tmp.stdout, dtype=np.float32).reshape(-1, 2).copy()


def store(x, path):
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-b:a", "320k", str(path)], input=x.astype(np.float32).tobytes(), check=True)


def blend(a, b, size):
    r = np.linspace(0, np.pi / 2, size, dtype=np.float32)[:, None]
    return a * np.cos(r) + b * np.sin(r)


def level(x, t, w=.08):
    part = x[max(0, int((t - w) * SR)):int((t + w) * SR)]
    return 10 * np.log10(float((part ** 2).mean()) + 1e-9) if len(part) else -90.


def fit(x, voice, a, b, bars, bar):
    """The song with `bars` cut out of (or, below 0, added to) the stretch a–b, at the quietest place of the voice."""
    d, h = abs(bars) * bar, int(.06 * SR)
    spots = np.arange(a, b - (d if bars > 0 else 0), .02) if b - a > d or bars < 0 else [a]
    p = min(spots, key=lambda t: max(level(voice, t), level(voice, t + d if bars > 0 else t), -45) + (t - a) * .01)
    i, k = int(p * SR), int(d * SR)
    if bars > 0:
        return np.concatenate([x[:i - h], blend(x[i - h:i + h], x[i + k - h:i + k + h], 2 * h), x[i + k + h:]])
    return np.concatenate([x[:i], x[max(0, i - k):i], x[i:]])  # sung over again anyway


def join(base, new, a, b, h=int(.04 * SR)):
    """new between a and b, base elsewhere, changed over where the two sound most alike."""
    n = min(len(base), len(new))
    base, new = base[:n], new[:n]

    def same(t):
        i, j = max(0, int((t - .25) * SR)), int((t + .25) * SR)
        u, v = base[i:j].mean(1), new[i:j].mean(1)
        return float(np.corrcoef(u, v)[0, 1]) if len(u) > 10 and u.std() > 0 and v.std() > 0 else 1.
    top = n / SR - .5
    p = max(np.arange(max(.3, a - .8), max(.4, a + .4), .05), key=same)
    q = max(np.arange(max(p + 1, b - .4), max(p + 1.1, min(top, b + 1)), .05), key=same)
    i, j = int(p * SR), int(q * SR)
    out = base.copy()
    out[i:j] = new[i:j]
    out[i:i + h] = blend(base[i:i + h], new[i:i + h], h)
    out[j - h:j] = blend(new[j - h:j], base[j - h:j], h)
    return out


def twin(found, first, last):
    """The same lines, sung well one after another somewhere else: (first, last) there, or None."""
    rows = found["lines"]
    size = last - first + 1
    for k in range(len(rows) - size + 1):
        if k + size <= first or k > last:
            part = rows[k:k + size]
            if [r["text"] for r in part] == [r["text"] for r in rows[first:last + 1]] and not any(r["state"] or r.get("over") for r in part):
                return k, k + size - 1
    return None


def carry(x, start, end, a, b, bar):
    """The stretch start–end of the song put over a–b, whole bars away."""
    h, tail = int(.05 * SR), int(1. * SR)
    d = int(np.ceil((a - start) / bar - .1)) * bar if a > start else -int((start - a) / bar + .1) * bar
    i, j, k = int(start * SR), int(end * SR), int(d * SR)
    if end + d > b + .2 or i + k < h or j + k + h > len(x):
        return None
    out, seg = x.copy(), x[i:j].copy()
    seg[:h] = blend(x[i + k:i + k + h], seg[:h], h)
    seg[-tail:] = blend(seg[-tail:], x[j + k - tail:j + k], tail)
    out[i + k:j + k] = seg
    return out


# ───── mending ─────
def parts(lyrics):
    """Number of the section of every line."""
    out, n = [], 0
    for r in lyrics.splitlines():
        if r.strip().startswith("["):
            n += 1
        elif r.strip():
            out.append(n)
    return out


def plan(found, first, last, total, part=None):
    """(a, b, bars too many) of the stretch to sing again; bars are only changed between two good lines.

    A pause at the edge of a section is music: it stays, and the lines get only the time next to their own section.
    """
    rows, bar = found["lines"], 240 / found["bpm"]
    unit = per_line(rows, bar)
    before = rows[first - 1] if first else None
    after = rows[last + 1] if last + 1 < len(rows) else None
    size = sum(need(r["text"], unit) for r in rows[first:last + 1]) * bar
    if before and after and before["end"] is not None and after["start"] is not None:
        a, b = before["end"] + .3, after["start"] - .15
        have = after["start"] - max(before["start"] + need(before["text"], unit) * bar, before["end"])
        bars = int(np.trunc(round((have - size) / bar, 1)))
        if bars > 0 and part and part[first - 1] != part[first] and part[last] == part[last + 1] or bars > 0 and part and part[first] == part[last] != part[first - 1]:
            return max(a, b - size - .5 * bar), b, 0
        if bars > 0 and part and part[first - 1] == part[first] == part[last] != part[last + 1]:
            return a, min(b, a + size + .5 * bar), 0
        return a, b, bars
    if before and before["end"] is not None:
        return before["end"] + .3, min(total - 1, before["end"] + .3 + size + bar), 0
    start = after["start"] if after and after["start"] is not None else total
    return max(.5, start - size - .5 * bar), start - .15, 0


def passes(texts, heard):
    share, again = compare(texts, heard)
    size = sum(len(resing_words(r)) for r in heard)
    return min(share) >= HEARD and not again and size <= sum(map(len, texts)) + 3, float(np.mean(share))


def listen(takes, a, b, work, log, room):
    """What is sung between a and b in each take: one separation and one reading for all."""
    edge, gap = 4., np.zeros((SR, 2), np.float32)
    parts, windows, t = [], [], 0.
    for x in takes:
        i, j = max(0, int((a - edge) * SR)), min(len(x), int((b + edge) * SR))
        windows.append([t + a - i / SR - .2, t + b - i / SR + .2])
        parts += [x[i:j], gap]
        t += (j - i) / SR + 1
    home = work / f"try-{random.getrandbits(40):x}"
    home.mkdir()
    sf.write(home / "all.wav", np.concatenate(parts), SR)
    with room():
        vocals, _ = resing.stems((home / "all.wav").resolve(), home.resolve())
    with room():
        return [w["rows"] for w in resing.hear(vocals, home, log, windows)]


def mend(source, lyrics, found, paint, work, log, room, tell):
    """([songs that sing every line], texts still not sung). paint(wav, a, b) -> file: only that stretch new."""
    base = load(source)
    voice = load(work / "stems/vocals.wav")
    bar, texts, songs, left = 240 / found["bpm"], words(lyrics), [base], []
    for first, last in reversed(stretches(found)):  # from the end, so that earlier times stay true
        wanted = texts[first:last + 1]
        a, b, bars = plan(found, first, last, len(songs[0]) / SR, parts(lyrics))
        if bars:
            songs = [fit(x, voice, a, b, bars, bar) for x in songs]
            voice = fit(voice, voice, a, b, bars, bar)
            b -= bars * bar
        good = []
        for turn in range(ROUNDS):
            made = []
            for n in range(TRIES):
                tell(f"重做 {clock(a)}–{clock(b)}“{wanted[0]}”{f'等 {len(wanted)} 句' if len(wanted) > 1 else ''}，第 {turn + 1} 轮第 {n + 1} 个")
                src = work / "paint.wav"
                sf.write(src, songs[0], SR, subtype="PCM_16")
                made.append(load(paint(src, a, b)))
            tell("听写核对重做的几个")
            for x, heard in zip(made, listen(made, a, b, work, log, room)):
                ok, share = passes(wanted, heard)
                if ok:
                    good.append((share, len(good), x))
            if good:
                break
        if good:
            good = [x for _, _, x in sorted(good, key=lambda g: -g[0])[:KEEP]]
            size = max(len(songs), len(good))
            songs = [join(songs[k % len(songs)], good[k % len(good)], a, b) for k in range(size)]
            continue
        same = twin(found, first, last)
        moved = None
        if same:
            rows = found["lines"]
            limit = rows[same[1] + 1]["start"] if same[1] + 1 < len(rows) and rows[same[1] + 1]["start"] else rows[same[1]]["end"] + bar
            moved = [carry(x, rows[same[0]]["start"] - .3, min(limit - .1, rows[same[1]]["end"] + .4), a, b, bar) for x in songs]
        if moved and all(x is not None for x in moved) and same[1] < first:
            songs = moved
        else:
            left += wanted
    return songs[:1] if left else songs, left
