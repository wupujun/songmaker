"""Pure logic for automatic lyric timelines: parsing, alignment DP, score split, validation.

Times are seconds. Manual anchors are used only by evaluate(), never by the pipeline.
"""
import functools
import re
import numpy as np

HAN = re.compile(r"[一-鿿]")
# Syllables without meaning. They stay in the original voice instead of being sung again.
VOCABLES = re.compile(r"[啦呜噢喔哦啊嗯哼噜哒嘟]{2,}|啦")
DEGREES = ["1", "#1", "2", "#2", "3", "4", "#4", "5", "#5", "6", "#6", "7"]


def lyric_lines(text):
    """Sung lines as lists of phrases (split on spaces and punctuation); tags are skipped."""
    out = []
    for row in re.sub(r"\[[^\]\n]*\]", "\n", text or "").splitlines():
        phrases = re.findall(r"[一-鿿]+", row)
        if re.search(r"[A-Za-z0-9]", row):
            raise ValueError(f"暂不支持含英文或数字的歌词行：{row.strip()}")
        if phrases:
            out.append(phrases)
    return out


def sung_lines(text):
    """lyric_lines without phrases made only of vocables, and where those were.

    A row [原声] marks any other sound to keep, such as talking.

    Returns the lines and a set of character positions: k means just before character k.
    """
    lines, spots, n = [], set(), 0
    text = re.sub(r"[~～]+", "", re.sub(r"\[原声\]", "\n啦啦\n", text or ""))
    for row in lyric_lines(text):
        kept = []
        for p in row:
            if VOCABLES.fullmatch(p):
                spots.add(n)
            else:
                kept.append(p)
                n += len(p)
        if kept:
            lines.append(kept)
    return lines, spots


def beside(lines, chars, problems):
    """Boundaries of the phrases that swallowed foreign sound, or next to uncovered voice."""
    ends = np.cumsum([0] + [len(p) for x in lines for p in x]).tolist()
    starts, out = [c["start"] for c in chars], set()
    for p in problems:
        if p["kind"] in ("字时长", "漏词"):
            k = int(np.searchsorted(ends, p["char"], side="right"))
            out |= {ends[k - 1], ends[k]}
        elif p["kind"] == "漏唱段":
            out |= {int(np.searchsorted(starts, p["start"]))} & set(ends)
        elif p["kind"] == "歌词不符":
            before = sum(len("".join(x)) for x in lines[:p["line"]])
            out |= {before, before + len("".join(lines[p["line"]]))}
    return out


def wordless(k, short=1.2, slow=.8):
    """True for a passage that is no missing lyric: a short interjection, humming or an instrument
    (few consonants), or la-la. Sung lines have at least one consonant onset per second."""
    d = k["end"] - k["start"]
    if k.get("level", 0) < FAINT:
        return True
    return d <= short or k["onsets"] < slow * d or (k["onsets"] >= 4 and k["la"] >= .5 * k["onsets"])


FAINT = -8.  # dB; softer than the singing around it: bleed from the backing or humming, not a lyric


def level(wav, sr, start, end, chars, near=20):
    """Loudness of a passage compared with the `near` characters sung before and after it, in dB."""
    def db(a, b):
        x = wav[round(a * sr):round(b * sr)]
        return 10 * np.log10(np.mean(x ** 2) + 1e-12) if len(x) else -120.
    own = [db(c["start"], c["end"]) for c in [c for c in chars if c["end"] <= start + .01][-near:] +
           [c for c in chars if c["start"] >= end - .01][:near]]
    return db(start, end) - float(np.median(own)) if own else 0.


def unclaimed(voiced, rate, taken, least=1., near=.15, join=1.):
    """[(start, end)] of singing that nobody has: at least `least` seconds of voice outside every taken (start, end)."""
    left = np.array(voiced, bool)
    for a, b in taken:
        left[max(0, round((a - near) * rate)):max(0, round((b + near) * rate))] = False
    at = np.flatnonzero(left)
    runs = np.split(at, np.flatnonzero(np.diff(at) > join * rate) + 1) if len(at) else []
    return [(round(float(r[0]) / rate, 4), round(float(r[-1] + 1) / rate, 4)) for r in runs if len(r) >= least * rate]


def drop(lines, chars, notes, kept, bad):
    """Take lines out of the song; their time stays in the original voice. bad: {line: why}."""
    first = np.cumsum([0] + [len("".join(p)) for p in lines]).tolist()
    left = [n for n in range(len(lines)) if n not in bad]
    new = {}  # old character position -> new one
    count = 0
    for n in range(len(lines)):
        for i in range(first[n], first[n + 1]):
            new[i] = count
            count += n not in bad
    new[first[-1]] = count
    out = [dict(k, before=new[k["before"]]) for k in kept]
    for n in sorted(bad):
        a, b = first[n], first[n + 1]
        lo, hi = chars[a]["start"], chars[b - 1]["end"]
        # Breaths and loose ends next to the line belong to it.
        if a and lo - chars[a - 1]["end"] < 1:
            lo = max(chars[a - 1]["end"], lo - .15)
        if b < len(chars) and chars[b]["start"] - hi < 1:
            hi = min(chars[b]["start"], hi + .15)
        out.append(dict(before=new[a], start=round(lo, 4), end=round(hi, 4), text=" ".join(lines[n]), why=bad[n]))
    out.sort(key=lambda k: k["start"])
    keep = [i for n in left for i in range(first[n], first[n + 1])]
    return [lines[n] for n in left], [chars[i] for i in keep], [notes[i] for i in keep], out


def salvage(lines, chars, notes, kept, check, least=.5):
    """Leave out the lines that fail the checks until the rest passes.

    check(lines, chars, notes, kept) returns problems. Gives (lines, chars, notes, kept, problems);
    problems stay when the fault is not in single lines or fewer than `least` of the characters are left.
    """
    total, was = len(chars), (lines, chars, notes, kept)
    problems = first = check(*was)
    while problems:
        bad = {p["line"]: p["kind"] for p in problems if p["line"] is not None}
        loose = [p for p in problems if p["line"] is None and p["kind"] == "漏唱段"]
        if len(bad) + len(loose) == 0 or any(p["line"] is None and p["kind"] != "漏唱段" for p in problems):
            return *was, first
        starts = [c["start"] for c in chars]
        kept = kept + [dict(before=int(np.searchsorted(starts, p["start"])), start=p["start"], end=p["end"], why="歌词没写")
                       for p in loose]
        lines, chars, notes, kept = drop(lines, chars, notes, kept, bad)
        if len(chars) < least * total:
            return *was, first
        problems = check(lines, chars, notes, kept)
    return lines, chars, notes, kept, []


def _forward(emit, score, skip, inner, edge):
    """Best way into every state at every frame: 0 stay, 1 from the previous state, 2 over a skipped one."""
    T, S = emit.shape
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        still, cross = edge[t, 0], edge[t, 1]
        for s in range(S - 1, -1, -1):  # downwards: the states before s still hold the last frame
            best, way = score[s] + still, 0
            if s > 0:
                one = score[s - 1] + (still if inner[s] else cross)
                if one > best:
                    best, way = one, 1
                if skip[s] and score[s - 2] + cross > best:
                    best, way = score[s - 2] + cross, 2
            score[s] = best + emit[t, s]
            back[t, s] = way
    return back, score


@functools.lru_cache(1)
def _walk():
    """Compiled where numba is installed: a whole song then takes a fraction of a second instead of many."""
    try:
        import numba
        return numba.njit(_forward)
    except ImportError:
        return _forward


def viterbi(emit, optional, edge=None, inner=None):
    """Align states to frames. emit is (frames, states) of log scores.

    States run in order; one marked optional may be skipped. edge (frames, 2) holds the log
    scores for (no boundary, boundary). States marked inner continue the previous one, so entering
    them costs no boundary; repeating a state this way sets a minimum duration. Returns the first frame of each state, -1 if skipped,
    and the last frame + 1 of each state.
    """
    T, S = emit.shape
    optional = np.asarray(optional, bool)
    if (~optional).sum() > T:
        raise ValueError("音频短于歌词所需的最少帧数。")
    if (optional[1:] & optional[:-1]).any():
        raise ValueError("可跳过状态不能相邻。")
    inner = np.zeros(S, bool) if inner is None else np.asarray(inner, bool)
    score = np.full(S, -np.inf)
    score[0] = emit[0, 0]
    if S > 1 and optional[0]:
        score[1] = emit[0, 1]
    skip = np.zeros(S, bool)
    skip[2:] = optional[1:-1]
    back, score = _walk()(emit, score, skip, inner, np.zeros((T, 2)) if edge is None else np.asarray(edge, np.float64))
    s = S - 1
    if S > 1 and optional[-1] and score[-2] > score[-1]:
        s = S - 2
    if not np.isfinite(score[s]):
        raise ValueError("歌词无法对齐到音频。")
    first, last = np.full(S, -1), np.full(S, -1)
    last[s] = T
    for t in range(T - 1, 0, -1):
        if back[t, s]:
            first[s] = t
            s -= back[t, s]
            last[s] = t
    first[s] = 0
    return first, last


def split_notes(chars, notes, min_note=.04):
    """Cut a note list at character times. Every note piece belongs to exactly one character."""
    out = []
    for i, c in enumerate(chars):
        row = []
        for n in notes:
            a, b = max(c["start"], n["start"]), min(c["end"], n["end"])
            if b - a >= min_note:
                if row and row[-1]["midi"] == n["midi"] and a - row[-1]["end"] < .03:
                    row[-1]["end"] = b
                else:
                    row.append(dict(char=i, start=a, end=b, midi=n["midi"]))
        out.append(row)
    return out


def jianpu(midi, tonic=60):
    octave, degree = divmod(midi - tonic, 12)
    return DEGREES[degree] + ("'" * octave if octave > 0 else "," * -octave)


def evaluate(pred, truth):
    e = np.asarray(pred, float) - np.asarray(truth, float)
    a = abs(e)
    return dict(n=len(a), median=round(float(np.median(a)), 3), bias=round(float(np.median(e)), 3),
                p90=round(float(np.quantile(a, .9)), 3), max=round(float(a.max()), 3),
                **{f"within_{k}ms": int((a <= k / 1000).sum()) for k in (50, 100, 200, 500)})


def runs(mask, hop):
    """[start, end) seconds for each run of True."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return [(a * hop, b * hop) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def repair_from_repeats(lines, chars, broken):
    """Re-time characters that got no note from other passes of the same line.

    Each one moves to the same relative place between its neighbours as in the sound passes.
    Returns new characters and the set of changed lines; anything not repairable is left alone.
    """
    chars, changed = [dict(c) for c in chars], set()
    text = ["".join(p) for p in lines]
    first = np.cumsum([0] + [len(t) for t in text])
    for i in sorted(broken):
        ln = int(np.searchsorted(first, i, side="right")) - 1
        k = i - first[ln]
        if not 0 < k < len(text[ln]) - 1:
            continue
        spots = []
        for other, t in enumerate(text):
            j = first[other] + k
            if other != ln and t == text[ln] and j not in broken:
                a, b = chars[j - 1]["start"], chars[j + 1]["start"]
                spots.append((chars[j]["start"] - a) / (b - a))
        if spots:
            a, b = chars[i - 1]["start"], chars[i + 1]["start"]
            at = round(a + float(np.median(spots)) * (b - a), 4)
            chars[i - 1]["end"] = min(chars[i - 1]["end"], at)
            chars[i].update(start=at, end=chars[i + 1]["start"], vowel=at, repaired=True)
            changed.add(ln)
    return chars, changed


def voiced_mask(wav, sr, hop=.01, below=31.):
    """Frames within `below` dB of the loud parts of the vocal stem."""
    n = round(sr * hop)
    db = 10 * np.log10((wav[:len(wav) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    return db > np.percentile(db, 95) - below


def validate(lines, chars, char_notes, voiced, hop, duration, *, min_char=.06, max_char=8.,
             min_voiced=.5, max_uncovered=.8, repeat_tolerance=.25,
             max_extra=2, min_score=.022, sure=.1, kept=()):
    """Check an alignment without ground truth. Returns a list of problems; empty means pass.

    voiced is a frame mask measured from the vocal stem, independent of the aligner.
    kept lists passages outside the lyrics that stay in the original voice.
    """
    problems, clear = [], set()

    def bad(kind, line, detail, **where):
        problems.append(dict(kind=kind, line=line, detail=detail, **where))
    want = ["".join(p) for p in lines]
    if "".join(c["text"] for c in chars) != "".join(want):
        bad("字数或字序", None, f"歌词 {len(''.join(want))} 字，时间线 {len(chars)} 字")
        return problems
    if len(char_notes) != len(chars):
        bad("音符覆盖", None, "音符分组数与字数不同")
        return problems
    voiced = np.asarray(voiced, bool)
    covered = np.zeros(len(voiced), bool)
    for k in kept:
        covered[int(k["start"] / hop):int(np.ceil(k["end"] / hop))] = True
    prev, i, rows = 0., 0, []
    for ln, text in enumerate(want):
        cs = chars[i:i + len(text)]
        for j, c in enumerate(cs, i):
            a, b = c["start"], c["end"]
            if a < prev - 1e-3:
                bad("句序", ln, f"“{c['text']}”早于前一字结束")
            prev = b
            if not 0 <= a < b <= duration + .05:
                bad("时间窗", ln, f"“{c['text']}”时间越界")
                continue
            if not min_char <= b - a <= max_char:
                bad("字时长", ln, f"“{c['text']}”时长 {b - a:.2f} 秒", char=j)
            m = voiced[int(a / hop):max(int(a / hop) + 1, int(b / hop))]
            covered[int(a / hop):int(np.ceil(b / hop))] = True
            if not len(m) or m.mean() < min_voiced:
                bad("无人声", ln, f"“{c['text']}”@{a:.2f} 秒处人声占比过低")
            if c.get("extra", 0) > max_extra:
                bad("漏词", ln, f"“{c['text']}”@{a:.2f} 秒内还有 {c['extra']} 次起音，歌词可能缺字", char=j)
            if not char_notes[j]:
                bad("音符覆盖", ln, f"“{c['text']}”没有音符")
            else:
                at = [a] + [t for n in char_notes[j] for t in (n["start"], n["end"])] + [b]
                hole = max(y - x for x, y in zip(at[::2], at[1::2]))
                if hole > .25:
                    bad("音符缺口", ln, f"“{c['text']}”@{a:.2f} 秒有 {hole:.2f} 秒没有音符")
        rows.append(np.array([c["start"] for c in cs]))
        if len(cs) > 2 and all("score" in c for c in cs):
            score = np.median([c["score"] for c in cs])
            if score < min_score:
                bad("歌词不符", ln, "实际发音与这句歌词对不上")
            if score > sure:
                clear.add(ln)
        sung = [(n["end"] - n["start"], abs(n["midi"] - n["sung"]) <= 1)
                for r in char_notes[i:i + len(text)] for n in r if n.get("sung")]
        if sung and sum(d for d, ok in sung if ok) < .8 * sum(d for d, _ in sung):
            bad("音高不符", ln, "简谱与实测音高相差超过一个半音的时长过多")
        i += len(text)
    for a, b in runs(voiced & ~covered, hop):
        if b - a > max_uncovered:
            bad("漏唱段", None, f"{a:.2f}–{b:.2f} 秒有人声但没有歌词", start=a, end=b)
    seen = {}
    for ln, text in enumerate(want):
        seen.setdefault(text, []).append(ln)
    for text, where in seen.items():
        if len(where) < 2 or len(text) < 3:
            continue
        rel = np.array([rows[k] - np.median(rows[k]) for k in where])
        off = abs(rel - np.median(rel, 0))
        for k, o in zip(where, off):
            # A slower last chorus is fine when the words can be heard clearly where they are.
            if np.median(o) > repeat_tolerance and k not in clear:
                bad("重复句不一致", k, f"“{text}”与其他遍的字距中位相差 {np.median(o):.2f} 秒")
    return problems
