"""Put new English words on a checked timeline: same times and notes, one syllable for one."""
import json
import sys
from pathlib import Path
from english import Letters, read


def main():
    model, timeline, words, out = map(Path, sys.argv[1:5])
    book, letter = str(next(model.rglob("ds_cmudict*.txt"))), Letters()
    song, rows = json.loads(timeline.read_text(encoding="utf-8")), words.read_text(encoding="utf-8").splitlines()
    if len(rows) != len(song["lines"]):
        raise ValueError("行数不同。")
    for x, row in zip(song["lines"], rows):
        new = [(w if k == 0 else "", r) for w, rs in read(row, book) for k, r in enumerate(rs)]
        if len(new) != len(x["chars"]):
            raise ValueError(f"音节数不同：{row}")
        sizes, chars = [len(p) for p in x["text"].split()], []
        for (w, r), c in zip(new, x["chars"]):
            chars.append({k: v for k, v in c.items() if k not in ("score", "extra", "vowel")} |
                         dict(text=letter(r), pinyin=r, word=w) | ({"beat": c["vowel"]} if "vowel" in c else {}))
        text = "".join(c["text"] for c in chars)
        parts = []
        for n in sizes:
            parts.append(text[:n])
            text = text[n:]
        x.update(chars=chars, text=" ".join(parts), words=row)
    out.write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
