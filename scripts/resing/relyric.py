"""Put new lyrics on a checked timeline. Every line must keep its character count and pauses.

Run with the Seed-VC environment and PYTHONPATH=data/models/hubertfa/pydeps:data/models/soulx/pydeps
"""
import argparse
import json
from pathlib import Path


# How long before its vowel a character begins, in seconds, by its initial. Measured on sung lines.
LEAD = {"": .1, "z": .17, "f": .16, "r": .14, "y": .12, "w": .11, "m": .14, "n": .14, "l": .15, "d": .12, "b": .1, "g": .12, "h": .17,
        "x": .2, "q": .22, "sh": .2, "s": .19, "c": .19, "ch": .21, "j": .2, "zh": .2, "t": .16, "k": .16, "p": .16}
SOUND = .1  # what must be left of a character for its vowel to be heard


def initial(pinyin):
    return next((k for k in sorted(LEAD, key=len, reverse=True) if k and pinyin.startswith(k)), "")


def make_room(old, new):
    """Start a new character earlier when its own consonant would leave nothing of it.

    A character that began with a vowel is too short for one that begins with a stop: the closure eats it. All others keep
    their times, moving them makes words less clear. `at` keeps the old times of a character that was moved, so that the
    pitch and the loudness of the original are still found.
    """
    first = [(c["start"], c["end"]) for c in new]
    sound = lambda c: c["end"] - c["start"] - LEAD[initial(c["pinyin"])]
    for i in range(1, len(new)):
        a, b, was = new[i - 1], new[i], old[i]
        missing = SOUND - sound(b)
        if b["text"] == was["text"] or missing < .02 or was["start"] - old[i - 1]["end"] > .06:  # as before, enough, or after a pause
            continue
        start = round(max(b["start"] - missing, b["start"] - max(0, sound(a) - SOUND), a["notes"][-1]["start"] + .06), 3)
        if start < b["start"] - .012:
            a["notes"][-1]["end"] = a["end"] = b["notes"][0]["start"] = b["start"] = start
    for c, (start, end) in zip(new, first):
        if (c["start"], c["end"]) != (start, end):
            c["at"] = [start, end]


def relyric(song, lines, readings, room=False):
    """New timeline: same times and notes, new characters. Raises when a line does not fit."""
    if not song["passed"]:
        raise ValueError("时间线未通过校验，不能换词。")
    if len(lines) != len(song["lines"]):
        raise ValueError(f"新词 {len(lines)} 句，时间线 {len(song['lines'])} 句。")
    out, i = [], 0
    for n, (new, old) in enumerate(zip(lines, song["lines"]), 1):
        if [len(p) for p in new] != [len(p) for p in old["text"].split()]:
            raise ValueError(f"第 {n} 句的字数或停顿与原词不同。")
        chars = []
        for text, c in zip("".join(new), old["chars"]):
            # Scores of the old words say nothing about the new ones.
            chars.append({k: v for k, v in c.items() if k not in ("score", "extra", "vowel")} |
                         dict(text=text, pinyin=readings[i], notes=[dict(x) for x in c["notes"]]) | ({"beat": c["vowel"]} if "vowel" in c else {}))
            i += 1
        if room:
            make_room(old["chars"], chars)
        out.append(old | dict(text=" ".join(new), chars=chars))
    if i != len(readings):
        raise ValueError("读音数与字数不同。")
    return song | dict(lines=out)


# Words that the pronunciation dictionary gets wrong in lyrics.
COMMON = {"嗯": "en1", "落了": "luo4 le5", "落满": "luo4 man3"}


def correct(text, readings, fixes):
    """Apply readings such as "落了=luo4 le5" wherever that phrase occurs in the text."""
    readings = list(readings)
    fixes = [f"{k}={v}" for k, v in COMMON.items() if k in text] + list(fixes)
    for fix in fixes:
        phrase, new = fix.split("=")
        new = new.split()
        if len(new) != len(phrase) or phrase not in text:
            raise ValueError(f"读音改正无法使用：{fix}")
        for i in range(len(text)):
            if text.startswith(phrase, i):
                readings[i:i + len(phrase)] = new
    return readings


if __name__ == "__main__":
    from align_core import sung_lines
    from hfa_align import Aligner
    ap = argparse.ArgumentParser()
    for name in ("timeline", "lyrics", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--read", action="append", default=[], help="fix a reading, e.g. 落了='luo4 le5'")
    ap.add_argument("--room", action="store_true", help="give every new character the time its consonant needs")
    a = ap.parse_args()
    lines, _ = sung_lines(a.lyrics.read_text(encoding="utf-8-sig"))
    song = relyric(json.loads(a.timeline.read_text(encoding="utf-8")), lines,
                   correct("".join(p for x in lines for p in x), Aligner.pinyin(lines), a.read), a.room)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(song, f, ensure_ascii=False, indent=1)
    for x in song["lines"]:
        print(x["text"], " ".join(c["pinyin"] for c in x["chars"]))
