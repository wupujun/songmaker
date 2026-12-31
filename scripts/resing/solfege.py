"""A checked timeline sung as numbered notation: every note gets its name (do re mi ...) in the key of the song.

usage: solfege.py timeline.json out.json
"""
import json
import sys
from pathlib import Path

NAMES = ("duo1", "哆"), ("lai2", "来"), ("mi1", "咪"), ("fa1", "发"), ("suo1", "索"), ("la1", "拉"), ("xi1", "西")
SCALE = (0, 2, 4, 5, 7, 9, 11)
SHORT = .16  # a shorter note is a grace note: it stays part of its neighbour


def tonic(notes):
    """Pitch class of do. notes: (midi, seconds). The major scale holding most of the singing; do, mi, sol decide a tie."""
    def weight(k):
        return sum(d * (1 + .25 * ((m - k) % 12 in (0, 4, 7)) + .1 * ((m - k) % 12 == 0)) for m, d in notes if (m - k) % 12 in SCALE)
    return max(range(12), key=weight)


def degree(midi, key):
    """0 to 6. A note outside the scale takes the name of the step just below, as in sharp fa."""
    return max(i for i, s in enumerate(SCALE) if s <= (midi - key) % 12)


def name(song, key=None):
    song = json.loads(json.dumps(song))
    if key is None:
        key = tonic([(n["midi"], n["end"] - n["start"]) for x in song["lines"] for c in x["chars"] for n in c["notes"]])
    for x in song["lines"]:
        out = []
        for c in x["chars"]:
            groups = []
            for n in c["notes"]:
                if groups and (n["end"] - n["start"] < SHORT or groups[-1][-1]["end"] - groups[-1][0]["start"] < SHORT or n["midi"] == groups[-1][-1]["midi"]):
                    groups[-1].append(n)
                else:
                    groups.append([n])
            for i, g in enumerate(groups):
                main = max(g, key=lambda n: n["end"] - n["start"])
                reading, text = NAMES[degree(main["midi"], key)]
                d = dict(c, text=text, pinyin=reading, notes=g, start=c["start"] if i == 0 else g[0]["start"],
                         end=c["end"] if i == len(groups) - 1 else g[-1]["end"])
                if i:  # a new syllable inside a held one starts with its note
                    d["vowel"] = d["start"]
                    d.pop("beat", None)
                out.append(d)
        x["chars"], x["text"] = out, "".join(c["text"] for c in out)
    song["key"] = key
    return song


if __name__ == "__main__":
    song = name(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    Path(sys.argv[2]).write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
    print("1 =", "C ♯C D ♭E E F ♯F G ♭A A ♭B B".split()[song["key"]], *(x["text"] for x in song["lines"]))
