"""English syllables for the aligner and the singing model.

A syllable is written as a reading such as en_HH-AH0 (phones of SoulX-Singer) and stands in the timeline as one
private character, so everything that counts characters works for English too. The word itself is kept beside it.
"""
import re
import sys
from functools import cache
from pathlib import Path

VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
ONSETS = {tuple(x.split()) for x in ("P R|P L|B R|B L|T R|D R|K R|K L|G R|G L|F R|F L|TH R|SH R|S P|S T|S K|S M|S N|S W|S L|T W|"
                                     "D W|K W|G W|P Y|B Y|K Y|M Y|F Y|V Y|HH Y|S P R|S T R|S K R|S P L|S K W").split("|")}
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*'?")


def arpa(phones):
    """Dictionary phones (hh ax l ow) as HH AH0 L OW1. The dictionary has no stress: the first full vowel gets it."""
    out, stressed = [], False
    full = sum(p.upper() in VOWELS or p == "ax" for p in phones) > 1
    for p in phones:
        p = {"_r": "r", "dx": "t"}.get(p, p)
        if p == "ax":
            out.append("AH0")
        elif p.upper() in VOWELS:
            out.append(p.upper() + ("0" if stressed and full else "1"))
            stressed = True
        else:
            out.append(p.upper())
    return out


def vowel(p):
    return p.rstrip("012") in VOWELS


def syllables(phones):
    """Split at the longest onset English allows."""
    at = [i for i, p in enumerate(phones) if vowel(p)]
    if not at:
        return []
    cuts = [0]
    for a, b in zip(at, at[1:]):
        k = b
        while k - 1 > a and phones[k - 1] != "NG" and (k == b or tuple(phones[k - 1:b]) in ONSETS):
            k -= 1
        cuts.append(k)
    return ["en_" + "-".join(phones[a:b]) for a, b in zip(cuts, cuts[1:] + [len(phones)])]


@cache
def dictionary(path):
    out = {}
    for row in Path(path).read_text(encoding="utf-8").splitlines():
        if "\t" in row:
            k, v = row.split("\t")
            out.setdefault(k.lower(), v.split())
    for k in [k for k in out if "'" in k.strip("'")]:  # dont, youre: online lyrics often drop the apostrophe
        out.setdefault(k.replace("'", ""), out[k])
    return out


SPELLED = [(a, b.split()) for a, b in (x.split(":") for x in (  # longest spelling first; good enough to place a rare word
    "tion:sh ax n|sion:zh ax n|ight:ay t|ough:ow|augh:ao|eigh:ey|tch:ch|dge:jh|sch:s k|igh:ay|air:eh r|ear:ih r|eer:ih r|our:aw r|"
    "oor:ao r|are:eh r|ire:ay r|ore:ao r|ure:uh r|ch:ch|sh:sh|th:th|ph:f|wh:w|ck:k|ng:ng|qu:k w|kn:n|wr:r|gh:g|ai:ey|ay:ey|au:ao|aw:ao|"
    "ea:iy|ee:iy|ei:iy|ey:iy|ew:uw|eu:uw|ie:iy|oa:ow|oi:oy|oy:oy|oo:uw|ou:aw|ow:ow|ue:uw|ui:uw|ar:aa r|er:er|ir:er|or:ao r|ur:er|"
    "a:ae|b:b|c:k|d:d|e:eh|f:f|g:g|h:hh|i:ih|j:jh|k:k|l:l|m:m|n:n|o:aa|p:p|q:k|r:r|s:s|t:t|u:ah|v:v|w:w|x:k s|y:ih|z:z").split("|"))]
LONG = dict(a="ey", e="iy", i="ay", o="ow", u="uw", y="ay")


def spell(k):
    """Phones of a word no dictionary has, from its spelling."""
    out, i = [], 0
    while i < len(k):
        rest = k[i:]
        if i and rest == "e" and any(p in LONG.values() or p.upper() in VOWELS for p in out):
            break  # silent
        if rest[0] in LONG and re.fullmatch(r"[aeiouy][bcdfgklmnpstvz]e(s|d)?", rest):  # late, times
            out += [LONG[rest[0]]] + spell(rest[1]) + (["z"] if rest[-1] == "s" else ["d"] if rest[-1] == "d" else [])
            break
        if rest[0] == "c" and rest[1:2] in tuple("eiy"):
            new, n = ["s"], 1
        elif rest == "le" and i and k[i - 1] not in "aeiouy":
            new, n = ["ax", "l"], 2
        elif rest == "y" and i:
            new, n = ["iy"] if any(p.upper() in VOWELS for p in out) else ["ay"], 1
        else:
            a, new = next(((a, b) for a, b in SPELLED if rest.startswith(a)), (rest[0], []))
            n = len(a)
        if not (out and new and out[-1] == new[0] and k[i - 1] == rest[0]):  # tt is one t
            out += new
        i += n
    return out


def guess(k, words):
    """Phones of a word that is not in the dictionary: a known word with an ending, or its spelling."""
    k = k.replace("'", "")
    find = lambda b: next((words[x] for x in (b, b + "e", b[:-1] if b[-2:-1] == b[-1:] else "", b[:-1] + "y" if b[-1:] == "i" else "") if x and x in words), None)
    known = lambda b: len(b) > 1 and (find(b) or (spell(b) if len(b) > 2 and re.search("[aeiouy]", b) else None))
    for end, tail in (("ing", ["ih", "ng"]), ("ness", ["n", "ax", "s"]), ("less", ["l", "ax", "s"]), ("est", ["ax", "s", "t"]), ("ly", ["l", "iy"]), ("er", ["er"])):
        if k.endswith(end) and find(k[:-len(end)]):
            return find(k[:-len(end)]) + tail
    if k.endswith("ed") and known(k[:-2]):
        base = known(k[:-2])
        return base + (["ax", "d"] if base[-1] in ("t", "d") else ["t"] if base[-1] in ("p", "k", "f", "s", "sh", "ch", "th") else ["d"])
    if k.endswith("s") and not k.endswith("ss") and known(k[:-2] if k.endswith("es") and not find(k[:-1]) else k[:-1]):
        base = known(k[:-2] if k.endswith("es") and not find(k[:-1]) else k[:-1])
        return base + (["ax", "z"] if base[-1] in ("s", "z", "sh", "ch", "jh", "zh") else ["s"] if base[-1] in ("p", "t", "k", "f", "th") else ["z"])
    return spell(k)


def read(text, path):
    """[(word, [readings])] of one phrase. A word that is not in the dictionary is read by its spelling."""
    words, out = dictionary(path), []
    for w in WORD.findall(text.replace("’", "'")):
        k = w.lower()
        phones = words.get(k) or words.get(k.strip("'"))
        if not phones and k.endswith("'s") and k[:-2] in words:
            base = words[k[:-2]]
            phones = base + (["ax", "z"] if base[-1] in ("s", "z", "sh", "ch", "jh", "zh") else ["s"] if base[-1] in ("p", "t", "k", "f", "th") else ["z"])
        if not phones and k.endswith("in'") and k[:-1] + "g" in words:
            phones = words[k[:-1] + "g"][:-1] + ["n"]
        if not phones:  # sleepyhead: two known words in one
            cut = next((i for i in range(len(k) - 3, 2, -1) if k[:i] in words and k[i:] in words), 0)
            phones = words[k[:cut]] + words[k[cut:]] if cut else None
        parts = syllables(arpa(phones or guess(k, words)))
        if not phones and parts:
            print(f"词典里没有 {w}，按拼写读作 {' '.join(parts)}", file=sys.stderr)
        if not parts:
            raise ValueError(f"词典里没有英文词 {w}。")
        out.append((w, parts))
    return out


class Letters:
    """One private character per different syllable."""
    def __init__(self):
        self.known = {}

    def __call__(self, reading):
        return self.known.setdefault(reading, chr(0xE000 + len(self.known)))


def names(reading):
    """Phones of a reading as the aligner calls them, and the place of the vowel."""
    phones = reading[3:].split("-")
    return ["en/" + ("ax" if p == "AH0" else p.rstrip("012").lower()) for p in phones], next(i for i, p in enumerate(phones) if vowel(p))
