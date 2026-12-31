"""A locked score in beats and numbers: reading, writing, and making one from what a guide sang. Only numpy.

A line of the score is {start, words, notes, beats, source}: first beat, characters, one group of numbers for each
character (5  or 3-2, low 5. high 1', a rest is 0) and as many groups of beats (.5 or .25+.5 for the notes of a group).
"""
import copy
import re
import statistics

STEPS = {0: "1", 1: "#1", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "#4", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
MAJOR = (0, 2, 4, 5, 7, 9, 11)
FAST = .2  # seconds for each character; a line faster than this was squeezed into a hole by the aligner, not sung


def number(midi, key):
    midi -= key
    high = midi // 12 - 5
    return STEPS[midi % 12] + ("'" * high if high > 0 else "." * -high)


def pitch(text, key):
    m = re.fullmatch(r"([#b]?[1-7])('*|\.*)", text)
    step = m and next((k for k, v in STEPS.items() if v == m[1]), None)
    if step is None:
        raise ValueError(f"看不懂的音“{text}”。用 1 到 7，低八度写 5. ，高八度写 1' ，停顿写 0。")
    return 60 + key + step + 12 * (len(m[2]) if "'" in m[2] else -len(m[2]))


def short(x):
    return f"{x:g}"


def parse(words, notes, beats, key):
    """[(character or None, [(midi, beats)])]; None is a rest."""
    notes, beats, words = notes.replace("’", "'").split(), beats.split(), re.sub(r"\s", "", words)
    if not re.fullmatch(r"[一-鿿]+", words):
        raise ValueError("词只能写汉字，不要标点。")
    if len(notes) != len(beats):
        raise ValueError(f"音有 {len(notes)} 组，拍有 {len(beats)} 组，要一样多。")
    if len([n for n in notes if n != "0"]) != len(words):
        raise ValueError(f"词有 {len(words)} 个字，音有 {len([n for n in notes if n != '0'])} 组（不算停顿 0），要一样多。")
    out, left = [], iter(words)
    for n, b in zip(notes, beats):
        try:
            sizes = [float(x) for x in b.split("+")]
        except ValueError:
            raise ValueError(f"看不懂的拍数“{b}”。") from None
        if n == "0":
            if not .1 <= sum(sizes) <= 16:
                raise ValueError(f"停顿“{b}”拍不合适，要在 0.125 到 16 之间。")
            out.append((None, [(0, sum(sizes))]))
            continue
        names = n.split("-")
        if len(sizes) == 1:
            sizes = [sizes[0] / len(names)] * len(names)
        if len(sizes) != len(names):
            raise ValueError(f"“{n}”有 {len(names)} 个音，“{b}”有 {len(sizes)} 个拍数，要一样多。")
        if not all(.1 <= x <= 16 for x in sizes):
            raise ValueError(f"“{b}”拍不合适，每个音要在 0.125 到 16 拍之间。")
        out.append((next(left), [(pitch(x, key), s) for x, s in zip(names, sizes)]))
    if out[0][0] is None or out[-1][0] is None:
        raise ValueError("一句的开头和结尾不能是停顿；要整句早一点或晚一点唱，用“整句移动”。")
    return out


def write(cells, key):
    """(notes, beats) of [(character or None, [(midi, beats)])]."""
    notes, beats = [], []
    for c, row in cells:
        notes.append("0" if c is None else "-".join(number(m, key) for m, _ in row))
        sizes = [s for _, s in row]
        beats.append(short(sum(sizes)) if len(set(sizes)) == 1 else "+".join(map(short, sizes)))
    return " ".join(notes), " ".join(beats)


def length(cells):
    return sum(s for _, row in cells for _, s in row)


def key_of(lines, given=None):
    """Tonic (semitones above C) of the major key whose scale holds most of what was sung; a tie goes to the wish."""
    held = [0.] * 12
    for n in (n for x in lines for c in x["chars"] for n in c["notes"]):
        held[n["midi"] % 12] += n["end"] - n["start"]
    whole = sum(held) or 1
    fit = lambda k: sum(held[(k + s) % 12] for s in MAJOR) / whole + .2 * (held[k] + held[(k + 9) % 12]) / whole + (.1 if k == given else 0)
    return max(range(12), key=fit)


def settle(line, short=.3, held=.6):
    """The aligner likes to give a held ending to the character before the last one. The last gets it back."""
    line = copy.deepcopy(line)
    if len(line["chars"]) < 2:
        return line
    before, last = line["chars"][-2:]
    n = before["notes"][-1]
    if last["end"] - last["start"] >= short or n["end"] - n["start"] < held:
        return line
    if len(before["notes"]) > 1:
        before["notes"].pop()
        at = n["start"]
    else:
        at = n["start"] + held / 2
        before["notes"][-1] = dict(n, end=at)
    before["end"] = last["start"] = at
    rest = [x for x in last["notes"] if x["midi"] != n["midi"]]
    last["notes"] = [dict(n, start=at, end=rest[0]["start"] if rest else max(last["end"], n["end"]))] + rest
    return line


def twin(lines):
    """A line stretched over humming that comes before it, sung again in the same words: it gets the timing of its twin."""
    span, out = lambda x: x["end"] - x["start"], [copy.deepcopy(x) for x in lines]
    for x in out:
        other = min((y for y in lines if y["text"] == x["text"]), key=span)
        if span(x) > 2 * span(other) + 1:
            by = x["chars"][-1]["start"] - other["chars"][-1]["start"]
            move = lambda d: dict(d, start=d["start"] + by, end=d["end"] + by)
            x["chars"] = [dict(move(c), notes=[move(n) for n in c["notes"]]) for c in other["chars"]]
            x.update(start=other["start"] + by, end=other["end"] + by)
    return out


def handback(lines):
    """A first character squeezed against the line before gets its note back from the held end of that line."""
    out = [copy.deepcopy(x) for x in lines]
    for a, b in zip(out, out[1:]):
        last, first = a["chars"][-1], b["chars"][0]
        if b["start"] - a["end"] > .05 or first["end"] - first["start"] >= .2 or len(last["notes"]) < 2 or len(b["chars"]) < 2:
            continue
        n, second = last["notes"].pop(), b["chars"][1]
        second["notes"] = first["notes"] + second["notes"]
        second["start"] = second["notes"][0]["start"]
        first.update(notes=[n], start=n["start"], end=n["end"])
        last["end"] = a["end"] = b["start"] = n["start"]
    return out


def onsets(cells, start):
    """Beat of every character."""
    out, t = [], start
    for c, row in cells:
        if c is not None:
            out.append(t)
        t += sum(s for _, s in row)
    return out


def quantise(lines, grid, beat, step):
    """Sung lines on the beat grid: [{start, cells}] in the same order, never overlapping."""
    snap = lambda t: round((t - grid) / beat / step) * step
    out = []
    for x in lines:
        chars, starts = x["chars"], []
        for c in chars:
            at = snap(c["start"])
            floor = starts[-1] + step if starts else (out[-1]["start"] + length(out[-1]["cells"]) if out else -1e9)
            if not starts and at < floor:  # the line before gives way first
                last = out[-1]["cells"][-1][1]
                give = min(floor - at, last[-1][1] - step)
                last[-1] = (last[-1][0], last[-1][1] - give)
                floor -= give
            starts.append(max(at, floor))
        cells = []
        for k, c in enumerate(chars):
            end = max(snap(c["end"]), starts[k] + step)
            if k + 1 < len(chars):
                if starts[k + 1] - end < .5:  # no rest inside a line for less than half a beat
                    end = starts[k + 1]
                end = min(end, starts[k + 1])
            row = []
            for n in c["notes"]:
                s = min(max(snap(n["start"]), starts[k]), end - step) if row else starts[k]
                if row and n["midi"] == row[-1][0]:
                    continue
                if row and s - row[-1][1] < step:  # the longer of two notes in one step
                    if n["end"] - n["start"] > row[-1][2]:
                        row[-1] = (n["midi"], row[-1][1], n["end"] - n["start"])
                    continue
                row.append((n["midi"], s, n["end"] - n["start"]))
            stops = [s for _, s, _ in row[1:]] + [end]
            cells.append((c["text"], [(m, e - s) for (m, s, _), e in zip(row, stops)]))
            if k + 1 < len(chars) and starts[k + 1] > end:
                cells.append((None, [(0, starts[k + 1] - end)]))
        if len(cells) > 1 and cells[-2][0]:  # the held end belongs to the last character, not to the one before
            before, last = cells[-2][1], cells[-1][1]
            if length(cells[-1:]) <= 2 * step and before[-1][1] >= 1:
                m, s = before.pop()
                if not before:
                    before.append((m, step * 2))
                    s -= step * 2
                last[0:1] = [(m, s), last[0]] if last[0][0] != m else [(m, s + last[0][1])]
        out.append(dict(start=starts[0], cells=cells))
    return out


def lend(cells, words):
    """The tune of one line for other words: the longest character is split, or the shortest dropped, until they fit."""
    rows = [list(row) for c, row in cells if c is not None]
    while len(rows) > len(words):
        k = min(range(len(rows) - 1), key=lambda i: sum(s for _, s in rows[i])) if len(rows) > 1 else 0
        rows.pop(k)
    while len(rows) < len(words):
        k = max(range(len(rows)), key=lambda i: sum(s for _, s in rows[i]))
        if len(rows[k]) > 1:
            rows[k:k + 1] = [rows[k][:1], rows[k][1:]]
        else:
            m, s = rows[k][0]
            rows[k:k + 1] = [[(m, s / 2)], [(m, s / 2)]]
    return list(zip(words, rows))


def squeeze(cells, room, step):
    """The same tune in at most `room` beats, or None: long notes give first, and no note gets shorter than a step."""
    cells = [(c, list(row)) for c, row in cells]
    while length(cells) > room + 1e-6:
        i, j = max(((i, j) for i, (_, row) in enumerate(cells) for j in range(len(row))), key=lambda p: cells[p[0]][1][p[1]][1])
        m, s = cells[i][1][j]
        if s - step < step - 1e-6:
            return None
        cells[i][1][j] = (m, s - step)
    return cells


def tones(chord):
    root = NAMES.index(chord.rstrip("m"))
    return {root, (root + (3 if chord.endswith("m") else 4)) % 12, (root + 7) % 12}


def place(cells, donor, low, high, late, step):
    """First beat for a borrowed line between two others: on the same beat of the bar as its donor if there is room."""
    size = length(cells)
    for unit in (4, 2, 1, step):
        spots = [low + k * step for k in range(int((high - low - size) / step + 1e-6) + 1)]
        spots = [t for t in spots if abs((t - donor + unit / 2) % unit - unit / 2) < 1e-6]
        if spots:
            return spots[-1] if late else spots[0]
    return None


def widen(sheet, before, after, want, step):
    """Room for lines squeezed out by the guide: the line before moves earlier, or the line after later, by whole beats."""
    end = lambda k: sheet[k]["start"] + length(sheet[k]["cells"])
    room = lambda: sheet[after]["start"] - end(before) - 2 * step
    for d in (4, 2, 1, 8):
        if room() >= want:
            return
        if room() + d < want and d != 8:
            continue
        for k, by in ((before, -d), (after, d)):
            others = [x for x in sheet if x != k]
            free = (all(sheet[k]["start"] + by >= end(x) + step for x in others if x < k) and sheet[k]["start"] + by >= 0 if by < 0
                    else all(end(k) + by <= sheet[x]["start"] - step for x in others if x > k))
            if free:
                sheet[k] = dict(sheet[k], start=sheet[k]["start"] + by, source=f"整句{'提前' if by < 0 else '推后'} {d} 拍，给旁边漏唱的句子让位置")
                break


def borrow(sheet, texts, sections, total, chord_at, step, beat):
    """Fill the lines that were not sung. sheet: {index: {start, cells}}, changed in place. Returns indexes left out.

    A line borrows the tune of the same words, else of a line with as many characters. It goes into the hole between
    its neighbours; the backing is never cut.
    """
    own, left, used = dict(sheet), [], []
    todo = [i for i in range(len(texts)) if i not in sheet]
    while todo:
        run = [todo.pop(0)]
        while todo and todo[0] == run[-1] + 1:
            run.append(todo.pop(0))
        before, after = max((k for k in own if k < run[0]), default=None), min((k for k in own if k > run[-1]), default=None)
        kin = lambda i: sorted(own, key=lambda k: (texts[k] != texts[i], abs(len(texts[k]) - len(texts[i])), k in used, abs(k - i)))
        if before is not None and after is not None:
            widen(sheet, before, after, sum(length(lend(own[kin(i)[0]]["cells"], texts[i])) + step for i in run) - step, step)
        low = sheet[before]["start"] + length(sheet[before]["cells"]) + step if before is not None else None
        high = sheet[after]["start"] - step if after is not None else total
        if low is None:
            low = max(0, high - 9 * len(run))
        low = -(-low // step) * step
        for n, i in enumerate(run):
            if not own:
                return run + left
            donor = kin(i)[0]
            room = (high - low) / (len(run) - n)  # lines still to come keep their share
            tune = squeeze(lend(own[donor]["cells"], texts[i]), room - (step if n + 1 < len(run) else 0), step)
            if tune is None or length(tune) * beat / len(texts[i]) < FAST:
                left.append(i)
                continue
            late = before is None or sections[i] != sections[before] and after is not None and sections[i] == sections[after]
            end = high if n + 1 == len(run) else low + room
            start = place(tune, own[donor]["start"], low, end, late, step)
            if start is None:
                start = low
            last, note = tune[-1][1], ""
            m, s = last[-1]
            chord = chord_at(start + length(tune) - s)
            if s >= 1 and chord and m % 12 not in tones(chord):
                near = [d for d in (2, -2, 1, -1) if (m + d) % 12 in tones(chord)]
                if near:
                    last[-1], note = (m + near[0], s), "，尾音配合和弦改过"
            sheet[i] = dict(start=start, cells=tune, donor=donor, source=f"补的，借“{texts[donor]}”的旋律{note}")
            used.append(donor)
            low = start + length(tune) + step
    return left


def octave(sheet, middle):
    """Octaves that bring the melody nearest to the usual pitch of the voice."""
    notes = [m for x in sheet.values() for c, row in x["cells"] if c for m, s in row for _ in range(max(1, round(s * 4)))]
    if not notes or not middle:
        return 0
    apart = statistics.median(notes) - middle
    return min((0, 12, -12), key=lambda s: (abs(apart + s), abs(s)))
