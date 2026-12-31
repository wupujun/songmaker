"""Put other words on some lines of a sung timeline; every other line stays exactly as it was sung.

The times come from the timeline of the original singer. Chinese keeps the count of characters, English of syllables.

usage: edit_lines.py original.json current.json changes.json model_dir out.json     changes: {"line index": "words"}
"""
import json
import re
import sys
from pathlib import Path
from english import Letters, read
from relyric import correct
from seat import seat

HAN = re.compile(r"[一-鿿]")


def layout(text, sizes):
    out = []
    for n in sizes:
        out.append(text[:n])
        text = text[n:]
    return " ".join(out)


def renew(line, words, readings, letters):
    """One line of the original timeline with new syllables. readings: [(character, reading, word)]."""
    if len(readings) != len(line["chars"]):
        raise ValueError(f"“{words}”需要 {len(line['chars'])} 个字或音节，现在 {len(readings)} 个。")
    chars = [{k: v for k, v in c.items() if k not in ("score", "extra", "vowel", "word")} | dict(text=t, pinyin=r) |
             (dict(word=w) if w is not None else {}) | ({"beat": c["vowel"]} if "vowel" in c else {})
             for c, (t, r, w) in zip(line["chars"], readings)]
    text = layout("".join(c["text"] for c in chars), [len(p) for p in line["text"].split()] or [len(chars)])
    return seat(dict(lines=[line | dict(chars=chars, text=text, words=words)]))["lines"][0]


def main():
    from hfa_align import Aligner
    first, now, changes, model, out = map(Path, sys.argv[1:6])
    first, now, changes = (json.loads(p.read_text(encoding="utf-8")) for p in (first, now, changes))
    book, letters = str(next(model.rglob("ds_cmudict*.txt"))), Letters()
    letters.known = {c["pinyin"]: c["text"] for x in now["lines"] for c in x["chars"] if c["pinyin"].startswith("en_")}
    used = set(letters.known.values())

    def letter(reading):
        if reading not in letters.known:
            letters.known[reading] = next(chr(k) for k in range(0xE000, 0xF8FF) if chr(k) not in used)
            used.add(letters.known[reading])
        return letters.known[reading]
    for k, words in changes.items():
        if HAN.search(words):
            text = "".join(HAN.findall(words))
            found = [(t, r, None) for t, r in zip(text, correct(text, Aligner.pinyin([[text]]), []))]
        else:
            found = [(letter(r), r, w if n == 0 else "") for w, rs in read(words, book) for n, r in enumerate(rs)]
        now["lines"][int(k)] = renew(first["lines"][int(k)], words, found, letters)
    out.write_text(json.dumps(now, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
