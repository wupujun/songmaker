"""Turn a checked timeline into SoulX-Singer score metadata, and join the rendered segments. Pure logic."""
import numpy as np

STEP = 50  # model frames per second



def phone(syllable):
    """SoulX-Singer writes the u-umlaut as u: (lv4 -> lu:4)."""
    return syllable if syllable.startswith("en_") else "zh_" + (syllable.replace("v", "u:") if syllable[0] in "ln" else syllable)


def known_reading(reading, citation, phones):
    """A reading the singing model has: itself, the character's citation tone, or another tone.

    The model lacks some sandhi and neutral tones (bu2, tou5). The score sets the pitch, so the
    tone matters little; the syllable never changes. None when no tone exists.
    """
    if reading.startswith("en_"):
        return reading if all("en_" + p in phones for p in reading[3:].split("-")) else None
    for r in (reading, citation, *(reading[:-1] + t for t in "41235")):
        if r[:-1] == reading[:-1] and phone(r) in phones:
            return r
    return None


def notes_on_grid(chars, lo, hi, least=4):
    """[(text, phone, pitch, type, frames)] filling lo..hi (frames) without overlap."""
    rows, t = [], lo
    for k, c in enumerate(chars):
        a = max(t, round(c["start"] * STEP))
        limit = round(chars[k + 1]["start"] * STEP) if k + 1 < len(chars) else hi
        b = min(limit, max(round(c["end"] * STEP), a + least))
        if b - a < least:
            raise ValueError(f"“{c['text']}”太短，无法演唱。")
        if a - t >= least:
            rows.append(("<SP>", "<SP>", 0, 1, a - t))
        elif rows and a > t:  # a gap this short is not a rest
            rows[-1] = rows[-1][:4] + (rows[-1][4] + a - t,)
        elif a > t:
            a = t
        cuts, pitch = [a], []
        for n in c["notes"]:
            s = min(max(round(n["start"] * STEP), a), b)
            if pitch and n["midi"] == pitch[-1]:
                continue
            if pitch and s - cuts[-1] < least:  # too short to sing: the later note wins
                pitch[-1] = n["midi"]
                continue
            if pitch and b - s < least:
                continue
            if pitch:
                cuts.append(s)
            pitch.append(n["midi"])
        if not pitch:
            raise ValueError(f"“{c['text']}”没有音符。")
        for j, (s, e) in enumerate(zip(cuts, cuts[1:] + [b])):
            rows.append((c["text"], phone(c["pinyin"]), pitch[j], 2 if j == 0 else 3, e - s))
        t = b
    if hi > t:
        rows.append(("<SP>", "<SP>", 0, 1, hi - t))
    if sum(r[4] for r in rows) != hi - lo:
        raise ValueError("乐谱总时长与时间窗不符。")
    return rows


def nudge(chars, moves, least=.1):
    """Copy of the characters with some starts moved: {index: seconds}. Joined neighbours stay joined."""
    chars = [dict(c, was=(c["start"], c["end"]), notes=[dict(n) for n in c["notes"]]) for c in chars]
    for i, by in moves.items():
        c, before = chars[i], chars[i - 1] if i else None
        joined = before and c["start"] - before["end"] < .06
        at = min(c["start"] + by, c["end"] - least)
        if before:
            at = max(at, before["start"] + least if joined else before["end"])
        c["start"] = max(0., at)
        if joined:
            before["end"] = c["start"]
            before["notes"] = [n for n in before["notes"] if n["start"] < c["start"]] or before["notes"][:1]
        c["notes"] = [n for n in c["notes"] if n["end"] > c["start"]] or c["notes"][-1:]
        c["notes"][0]["start"] = c["start"]
    return chars


def hiss(x, sr):
    """Per 10 ms: level of s-like sounds above the sung vowels around them in dB, -inf elsewhere."""
    n, hop = round(sr * .04), sr // 100
    f = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n)), n)[::hop][:len(x) // hop + 1]
    freq = np.fft.rfftfreq(n, 1 / sr)
    p = np.concatenate([abs(np.fft.rfft(b * np.hanning(n))) ** 2 for b in np.array_split(f, max(1, len(f) // 2000))])
    level, high = 10 * np.log10(p.sum(1) + 1e-9), p[:, freq > 3500].sum(1) / (p.sum(1) + 1e-12)
    vowel = np.where((high < .3) & (level > level.max() - 45), level, np.nan)
    out = np.full(len(level), -np.inf)
    for i in np.flatnonzero((high > .6) & (level > level.max() - 45)):
        near = vowel[max(0, i - 50):i + 51]
        if np.isfinite(near).sum() >= 10:
            out[i] = level[i] - np.nanpercentile(near, 70)
    return out


def tame(x, sr, cap):
    """Lower s-like sounds that stand out more than `cap` dB."""
    over = np.maximum(hiss(x, sr) - cap, 0)
    over = np.convolve(np.pad(over, 2, mode="edge"), np.ones(3) / 3, "same")[2:-2]
    wide = np.maximum(over, np.maximum(np.roll(over, 1), np.roll(over, -1)))
    return x * 10 ** (-np.interp(np.arange(len(x)) / (sr // 100), np.arange(len(wide)), wide) / 20).astype(np.float32)


def context(chars, seconds=.8, most=4):
    """The few characters nearest the start of the list that last about `seconds`."""
    n = 1
    while n < min(most, len(chars)) and chars[n - 1]["end"] - chars[0]["start"] < seconds:
        n += 1
    return n


def split(lines, least=.25, near=1.5):
    """Lines divided at their inner pauses. English lines often run into the next one but rest in the middle.

    Times before nudge() count, so that every take of a song is cut at the same places.
    """
    out = []
    for x in lines:
        chars, first = x["chars"], 0
        was = [c.get("was", (c["start"], c["end"])) for c in chars]
        ends = [x["start"], x["end"]]
        for k in range(2, len(chars) - 1):
            if k - first >= 2 and least <= was[k][0] - was[k - 1][1] < near:
                out.append(dict(chars=chars[first:k], start=was[first][0] if first else ends[0], end=was[k - 1][1]))
                first = k
        out.append(dict(chars=chars[first:], start=was[first][0] if first else ends[0], end=ends[1]))
    return out


def phrases(lines, longest=11., near=1.5, stretch=3.):
    """Lines grouped into what is sung in one go. Swapping segments is silent only in a pause, so the cuts
    go to the longest pauses; a segment may run over by `stretch` seconds rather than be cut inside the voice."""
    best = [(0., None)]  # cost of the first n lines, start of their last group
    for n in range(1, len(lines) + 1):
        options = []
        for k in range(n - 1, -1, -1):
            size = lines[n - 1]["end"] - lines[k]["start"]
            if k < n - 1 and (size > longest + stretch or lines[k + 1]["start"] - lines[k]["end"] >= near):
                break
            pause = lines[k]["start"] - lines[k - 1]["end"] if k else near
            cut = 0. if pause >= near else 1. + 8. * max(0., .4 - pause) / .4  # a cut in the voice costs most
            options.append((round(best[k][0] + cut + max(0., size - longest), 6), -k))
        cost, k = min(options)
        best.append((cost, -k))
    out, n = [], len(lines)
    while n:
        k = best[n][1]
        out.append(list(lines[k:n]))
        n = k
    return out[::-1]


def segments(result, duration, longest=11., lead=.4, near=1.5, inner=True):
    """Group lines, or parts of lines between pauses, into segments that overlap their neighbours.

    The model breathes in at the end of whatever it is given and starts with a short burst, so
    each segment also sings a few characters of the lines around it. `core` is the part to keep.
    inner=False cuts only between lines, as songs made before December 25, 2026 were cut.
    """
    if not result["passed"]:
        raise ValueError("时间线未通过校验，不能合成。")
    groups = phrases(split(result["lines"], near=near) if inner else result["lines"], longest, near)
    out = []
    for i, g in enumerate(groups):
        chars = [c for x in g for c in x["chars"]]
        core = [chars[0]["start"], chars[-1]["end"]]
        if i and core[0] - groups[i - 1][-1]["end"] < near:
            row = groups[i - 1][-1]["chars"]
            back = [dict(start=-c["end"], end=-c["start"]) for c in reversed(row)]
            chars = row[-context(back):] + chars
        if i + 1 < len(groups) and groups[i + 1][0]["start"] - core[1] < near:
            row = groups[i + 1][0]["chars"]
            chars = chars + row[:context(row)]
        lo = round(max(0., chars[0]["start"] - lead) * STEP)
        hi = round(min(duration, chars[-1]["end"] + lead) * STEP)
        rows = notes_on_grid(chars, lo, hi)
        cols = list(zip(*rows))
        out.append(dict(text=" ".join(cols[0]), phoneme=" ".join(cols[1]),
                        duration=" ".join(f"{n / STEP:.2f}" for n in cols[4]),
                        note_pitch=" ".join(map(str, cols[2])), note_type=" ".join(map(str, cols[3])),
                        language="Mandarin", index=str(i), time=[lo * 1000 // STEP, hi * 1000 // STEP], core=core))
    return out


def holds(core, line):
    """Whether a segment sings this line. Moved starts can put its edges a little inside the line."""
    return core[0] <= (line[0] + line[1]) / 2 <= core[1]


def shares(core, lines, edge=.3, least=.2):
    """[(line number, start, end)] a segment sings: whole lines, or its part of a line that is cut at an inner pause."""
    out = []
    for i, (a, b) in enumerate(lines):
        lo, hi = max(a, core[0]), min(b, core[1])
        if holds(core, (a, b)) and lo - a <= edge and b - hi <= edge:
            out.append((i, a, b))
        elif hi - lo >= least:
            out.append((i, lo, hi))
    return out


def loudness(x, sr, a, b):
    part = x[max(0, round(a * sr)):round(b * sr)]
    return 10 * np.log10(np.mean(part ** 2) + 1e-10)


def level_lines(x, sr, start, spans, goals, most=3.):
    """Move each line toward its loudness goal (dB) by at most `most` dB, changing only between lines."""
    gains = [np.clip(g - loudness(x, sr, a - start, b - start), -most, most) for (a, b), g in zip(spans, goals)]
    if not gains:
        return x
    t = [v for a, b in spans for v in (a - start, b - start)]
    return x * 10 ** (np.interp(np.arange(len(x)) / sr, t, np.repeat(gains, 2)) / 20).astype(np.float32)


def soften(x, ref, sr, chars, over=4., most=8., ramp=.04):
    """Lower syllables that jump out of the original's rise and fall. Another random seed sings them as loud again.

    x and ref share sample rate and time. Returns the audio and [(start, dB)] of what was lowered.
    """
    n = sr // 100
    level = lambda v: 10 * np.log10(np.convolve((v[:len(v) // n * n].reshape(-1, n) ** 2).mean(1), np.ones(3) / 3, "same") + 1e-9)
    mine, own = level(x), level(ref)
    d = np.full(len(chars), np.nan)
    for i, c in enumerate(chars):
        a, b = round(c["start"] * 100), min(round(c["end"] * 100), len(mine), len(own))
        if b - a >= 8:
            d[i] = np.percentile(mine[a:b], 80) - np.percentile(own[a:b], 80)
    if np.isfinite(d).sum() < 8:
        return x, []
    d -= np.nanmedian(d)
    gain, done = np.zeros(len(x) // n + 1), []
    for c, v in zip(chars, d):
        if v > over:
            by = -min(v - over, most)
            gain[round(c["start"] * 100):round(c["end"] * 100)] = by
            done.append((c["start"], round(float(by), 1)))
    k = np.hanning(round(ramp * 100) * 2 + 3)
    gain = np.convolve(gain, k / k.sum(), "same")
    return x * 10 ** (np.interp(np.arange(len(x)) / n, np.arange(len(gain)) + .5, gain) / 20).astype(np.float32), done


def join(parts, sr, length, near=1.5, fade=.04):
    """Sum rendered segments on the absolute axis. parts: [(start, audio, (core start, core end))].

    Neighbours swap at the quietest moment of the shared gap, where a breath has ended and the
    next word has not begun. Returns the audio and the swap times.
    """
    out, swaps = np.zeros(length, np.float32), []
    left = [None] * (len(parts) + 1)
    for i in range(1, len(parts)):
        (s0, x0, c0), (s1, x1, c1) = parts[i - 1], parts[i]
        if c1[0] - c0[1] >= near:
            continue
        lo, hi = c0[1] + fade / 2, c1[0] - fade
        spots = np.arange(lo, hi, .005) if hi - lo > .005 else np.array([(c0[1] + c1[0]) / 2])
        cost = [max(loudness(x0, sr, t - s0 - .02, t - s0 + .02), loudness(x1, sr, t - s1 - .02, t - s1 + .02))
                for t in spots]
        left[i] = float(spots[int(np.argmin(cost))])
        swaps.append(left[i])
    for i, (s, x, core) in enumerate(parts):
        t = s + np.arange(len(x)) / sr
        gain = np.ones(len(x))
        if left[i] is None:
            gain *= np.clip((t - core[0] + .25) / .15, 0, 1)
        else:
            gain *= np.sin(np.clip((t - left[i]) / fade + .5, 0, 1) * np.pi / 2)
        if left[i + 1] is None:
            gain *= np.clip((core[1] + .35 - t) / .25, 0, 1)
        else:
            gain *= np.cos(np.clip((t - left[i + 1]) / fade + .5, 0, 1) * np.pi / 2)
        a = round(s * sr)
        n = min(len(x), length - a)
        out[a:a + n] += (x * gain)[:n].astype(np.float32)
    return out, swaps
