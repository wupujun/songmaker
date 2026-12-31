"""English syllables put where the singing model needs them, so that its vowels fall where the singer's do.

A singer closes the mouth for a b or d up to 0.2 s before the vowel; the model spends about 0.05 s on it. Started at
the closure, its vowel comes too early, and a closure written as a rest makes it breathe in the middle of a phrase.

usage: seat.py timeline.json out.json
"""
import json
import sys
from pathlib import Path

ONE, MORE = .05, .13  # seconds the model takes for one consonant and for several (measured on 8 songs)
LEAST, REST = .1, .25  # shortest syllable; a shorter gap inside a line is a closed mouth, not a rest


def lead(reading):
    """Seconds the model needs before the vowel of an ARPA syllable such as en_S-M-AO1-L."""
    phones = reading[3:].split("-")
    n = next((i for i, p in enumerate(phones) if p[-1].isdigit()), 0)
    return 0. if n == 0 else ONE if n == 1 else MORE


def seat(song):
    """Copy of a timeline with syllables started `lead` before their vowel and no rests inside words sung together."""
    song = json.loads(json.dumps(song))
    for line in song["lines"]:
        before = None
        for c in line["chars"]:
            vowel = c.get("beat", c.get("vowel"))
            joined = before is not None and c["start"] - before["end"] < REST
            if vowel is not None and c["pinyin"].startswith("en_"):
                at = min(vowel - lead(c["pinyin"]), c["end"] - LEAST)
                if at > c["start"] + .02:  # only later: the closed mouth belongs to the syllable before
                    c["start"] = round(at, 4)
                    c["notes"] = [n for n in c["notes"] if n["end"] > at + .04] or c["notes"][-1:]
                    c["notes"][0]["start"] = c["start"]
            if joined:
                before["end"] = before["notes"][-1]["end"] = c["start"]
            before = c
        line["start"], line["end"] = line["chars"][0]["start"], line["chars"][-1]["end"]
    return song


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(seat(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), ensure_ascii=False, indent=1), encoding="utf-8")
