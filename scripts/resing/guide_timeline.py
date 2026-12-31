"""Timeline of a guide that another voice will sing: auto_timeline.py with one check relaxed.

The guide is only a melody. A mumbled or breathy syllable is no fault as long as the line around it is sung,
because the other voice sings every word clearly.
"""
import json
import sys
from pathlib import Path
import numpy as np
import align_core as core
import auto_timeline

SUNG, EACH, HOLD, HOLE = .5, .25, 3., 1.  # share of a line with a voice in it, seconds for each character, longest last syllable of an endless line, longest gap to sing over
strict, listen, place = core.validate, auto_timeline.transcribe, auto_timeline.settle


def fill(notes, spare, chars, sizes):
    """Syllables without a note take the pitch of the nearest one in their line, when at least half of the line has notes."""
    a = 0
    for n in sizes:
        row = range(a, a + n)
        a += n
        known = [i for i in row if notes[i] or spare[i]]
        if len(known) * 2 < n or sum(chars[i]["end"] - chars[i]["start"] for i in row) < EACH * n:
            continue
        for i in row:
            if i not in known:
                near = min(known, key=lambda k: (abs(k - i), k > i))
                pitch = (notes[near] or spare[near])[-1 if near < i else 0]["midi"]
                notes[i] = [dict(start=chars[i]["start"], end=chars[i]["end"], midi=pitch, sung=None)]
            elif notes[i]:
                notes[i] = join(notes[i], chars[i]["start"], chars[i]["end"])
                if chars[i]["end"] - notes[i][-1]["end"] > HOLE:  # silence after the syllable
                    chars[i]["end"] = notes[i][-1]["end"]
    return notes, spare


def join(notes, start, end):
    """Notes of one syllable without the short gaps where its pitch was not heard."""
    out = [dict(n) for n in notes]
    if .25 < out[0]["start"] - start <= HOLE:
        out[0]["start"] = start
    for a, b in zip(out, out[1:] + [dict(start=end)]):
        if .25 < b["start"] - a["end"] <= HOLE:
            a["end"] = b["start"]
    return out


def settle(aligner, lines, *more):
    """The humming after the last word is not part of the word: a line that seems endless ends soon after it."""
    chars, kept = place(aligner, lines, *more)
    a = 0
    for n in (len("".join(p)) for p in lines):
        row = chars[a:a + n]
        a += n
        if row[-1]["end"] - row[0]["start"] > auto_timeline.LIMIT - 1:
            row[-1]["end"] = min(row[-1]["end"], row[-1]["start"] + HOLD)
    return chars, kept


def transcribe(lines, chars, vocals, **more):
    notes, spare = listen(lines, chars, vocals, **more)
    return (notes, spare) if more else fill(list(notes), spare, chars, [len("".join(p)) for p in lines])


def lenient(lines, chars, notes, voiced, hop, duration, **more):
    problems = strict(lines, chars, notes, voiced, hop, duration, **more)
    ends = np.cumsum([0] + [len("".join(p)) for p in lines]).tolist()
    ok = set()
    for n, (a, b) in enumerate(zip(ends, ends[1:])):
        if b > a and b <= len(chars):
            row = chars[a:b]
            heard = [voiced[int(c["start"] / hop):max(int(c["start"] / hop) + 1, int(c["end"] / hop))] for c in row]
            if np.concatenate(heard).mean() >= SUNG and sum(c["end"] - c["start"] for c in row) >= EACH * len(row):
                ok.add(n)
    return [p for p in problems if not (p["kind"] == "无人声" and p["line"] in ok)]


if __name__ == "__main__":
    model, vocals, lyrics, out = map(Path, sys.argv[1:5])
    core.validate, auto_timeline.transcribe, auto_timeline.settle = lenient, transcribe, settle
    result = auto_timeline.extract(model, vocals, lyrics.read_text(encoding="utf-8"))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(0 if result["passed"] else 2)
