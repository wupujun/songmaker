"""Fit pasted lyrics to what was heard in this recording: which lines are sung, in which order, how often.

The pasted lyrics give the words, the recording gives the order. No times are taken from anywhere else;
auto_timeline.py finds them afterwards. Run with the Seed-VC environment and pypinyin on PYTHONPATH.
"""
import argparse
import json
import re
from pathlib import Path

HAN = re.compile(r"[一-鿿]+")
VOCABLES = re.compile(r"[啦呜噢喔哦啊嗯哼噜哒嘟]{2,}|啦")
JUMP = 2.5     # price of leaving the written order, in wrong characters
EXTRA = .6     # price of a heard character that belongs to no line
SOUND = "[原声]"
INITIAL = re.compile(r"zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw]?")
# Sounds that singers and the listening model mix up easily.
NEAR = [{"zh", "z", "j"}, {"ch", "c", "q"}, {"sh", "s", "x"}, {"n", "l", "r"}, {"f", "h"}, {"b", "p"}, {"d", "t"}, {"g", "k"}]
ENDINGS = str.maketrans({"v": "u"})


def apart(a, b):
    """0 for the same syllable (tones do not count: singing hides them), 1 for unrelated ones."""
    if a == b:
        return 0.
    (i, f), (j, g) = ((INITIAL.match(x)[0], x[len(INITIAL.match(x)[0]):].translate(ENDINGS)) for x in (a, b))
    start = 0. if i == j else .4 if any(i in s and j in s for s in NEAR) else .7
    if f == g:
        return start
    end = .3 if f.removesuffix("g") == g.removesuffix("g") or f[-2:] == g[-2:] else .8
    return min(1., start + end)


def written(text):
    """Phrases of the pasted lyrics: [(row, phrase or None for a passage of other sound)]."""
    out = []
    for n, row in enumerate(re.sub(r"(\[原声\])", r"\n\1\n", text).splitlines()):
        if row.strip() == SOUND:
            out.append((n, None))
        out += [(n, p) for p in HAN.findall(re.sub(r"\[[^\]]*\]", "", row))]
    return out


def follow(units, heard):
    """Cheapest way to read the heard syllables along the written phrases.

    units: list of syllable lists, None for a passage of other sound. heard: list of syllables, None where
    something could not be written down. Returns [(unit, [(position in unit, position in heard)])] in sung
    order, and the positions of heard syllables that fit nowhere.
    """
    # A place is (unit, characters of it already sung). Place 0 of a unit is also the end of the one before.
    at, size = [], [0 if u is None else len(u) for u in units]
    for n, s in enumerate(size):
        at.append(sum(size[:n]) + n)
    total, count = sum(size) + len(size), len(units)
    INF = 1e9
    cost = [INF] * total
    out_cost, back, out_back, enter = INF, [], [], []

    def close(cost, back, out_cost, out_back):
        """Moves that use no heard syllable: leave a unit, enter the next or any other, skip characters."""
        ends = [(cost[at[n] + size[n]], n) for n in range(count)]
        for _ in range(3):
            best, who = min(ends)
            if best + JUMP < out_cost:
                out_cost, out_back = best + JUMP, ("end", who)
            for n in range(count):
                k = at[n]
                choices = [(cost[k], back[k]), (out_cost, ("out",))]
                if n:
                    choices.append((ends[n - 1][0], ("end", n - 1)))
                choices.append((best + JUMP, ("end", who)))
                c, b = min(choices, key=lambda x: x[0])
                if c < cost[k]:
                    cost[k], back[k] = c, b
                for i in range(1, size[n] + 1):
                    if cost[k + i - 1] + 1 < cost[k + i]:
                        cost[k + i], back[k + i] = cost[k + i - 1] + 1, ("skip",)
            new = [(cost[at[n] + size[n]], n) for n in range(count)]
            if new == ends:
                break
            ends = new
        return out_cost, out_back
    history = []
    first = [None] * total
    cost[0] = 0.
    first[0] = ("start",)
    out_cost, out_b = JUMP, ("start",)
    for n in range(1, count):
        cost[at[n]], first[at[n]] = JUMP, ("start",)
    out_cost, out_b = close(cost, first, out_cost, out_b)
    history.append((first, out_b))
    for h in heard:
        new, back = [INF] * total, [None] * total
        for n, u in enumerate(units):
            k = at[n]
            if u is None:  # other sound takes in anything, but words that fit a line are better there
                new[k], back[k] = cost[k] + (.05 if h is None else EXTRA), ("sound",)
                continue
            for i in range(size[n] + 1):
                stay = cost[k + i] + (.2 if h is None else 1.)
                if stay < new[k + i]:
                    new[k + i], back[k + i] = stay, ("extra",)
                if i and h is not None:
                    c = cost[k + i - 1] + 1.5 * apart(u[i - 1], h)
                    if c <= new[k + i]:
                        new[k + i], back[k + i] = c, ("sing",)
        o, ob = out_cost + (.05 if h is None else EXTRA), ("extra",)
        o, ob = close(new, back, o, ob)
        cost, out_cost = new, o
        history.append((back, ob))
    # Walk back from the cheapest end of a phrase.
    last = min(range(count), key=lambda n: cost[at[n] + size[n]] + (0 if n == count - 1 else JUMP * .4))
    t, n, i, out = len(heard), last, size[last], cost[at[last] + size[last]] > out_cost
    path, loose = [[last, []]] if not out else [], []
    while True:
        move = history[t][1] if out else history[t][0][at[n] + i]
        if move[0] == "start":
            break
        if out:
            if move[0] == "extra":
                t -= 1
                loose.append(t)
            else:
                out, n = False, move[1]
                i = size[n]
                path.append([n, []])
        elif move[0] == "sing":
            t, i = t - 1, i - 1
            path[-1][1].append((i, t))
        elif move[0] == "skip":
            i -= 1
        elif move[0] in ("extra", "sound"):
            t -= 1
        elif move[0] == "out":
            out = True
        else:
            n = move[1]
            i = size[n]
            path.append([n, []])
    return [(n, hits[::-1]) for n, hits in reversed(path)], loose[::-1]


def arrange(text, rows, sounds):
    """Pasted lyrics in the order they are sung in this recording.

    rows: heard rows in time order. sounds(phrases) gives one toneless syllable per character.
    Returns text, changes (sentences for the user), notes {line: remark} and fit (share of heard syllables explained).
    """
    units = written(text)
    if not any(p for _, p in units):
        return dict(text=text, changes=[], notes={}, fit=0.)
    ref = iter(sounds([p for _, p in units if p]))
    said = [None if p is None else [next(ref) for _ in p] for _, p in units]
    pieces = [p for r in rows for p in ([None] if r == SOUND else HAN.findall(r))]
    spoken = iter(sounds([p for p in pieces if p and not VOCABLES.fullmatch(p)]))
    heard, words = [], []
    for p in pieces:
        if p is None or VOCABLES.fullmatch(p):
            heard.append(None)
            words.append("")
        else:
            heard += [next(spoken) for _ in p]
            words += list(p)
    la = [p is not None and bool(VOCABLES.fullmatch(p)) for _, p in units]
    core = [n for n in range(len(units)) if not la[n]]  # la-la goes along with the phrase before it
    if not core or not any(heard):
        return dict(text=text, changes=[], notes={}, fit=0.)
    path, loose = follow([said[n] for n in core], heard)
    path = [(core[n], hits) for n, hits in path]
    good = sum(apart(said[n][i], heard[t]) <= .4 for n, hits in path for i, t in hits)
    fit = good / sum(h is not None for h in heard)
    if fit < .5:  # other words, or nothing heard properly: do not guess
        return dict(text=text, changes=[], notes={}, fit=round(fit, 3))
    # A phrase counts as sung when a good part of it was heard. In written order it also counts when something
    # was heard there that could not be written down: the listening model may have missed it.
    order, before = [], -1
    for n, hits in path:
        own = said[n]
        sure = own is None or sum(apart(own[i], heard[t]) <= .4 for i, t in hits) >= .4 * len(own)
        order.append((n, sure, [t for _, t in hits]))
    sung = []
    for k, (n, sure, spot) in enumerate(order):
        if sure:
            sung.append(n)
            continue
        lo = max((t for _, _, s in order[:k] for t in s), default=-1)
        hi = min((t for _, _, s in order[k + 1:] for t in s), default=len(heard))
        if lo + 1 < hi and any(h is None for h in heard[lo + 1:hi]) or len(spot) >= .5 * len(said[n]):
            sung.append(n)
    # Phrases left out by a jump forward, over something that could not be written down, stay too: the listening
    # model may have missed them. A line that was heard elsewhere is more likely written once too often.
    full, known = [], {units[n][1] for n in sung}
    for n in sung:
        if full and n > full[-1] + 1 and not all(la[m] for m in range(full[-1] + 1, n)):
            a = max((t for m, _, s in order if m == full[-1] for t in s), default=-1)
            b = min((t for m, _, s in order if m == n for t in s if t > a), default=a)
            if any(h is None for h in heard[a + 1:b]):
                full += [m for m in range(full[-1] + 1, n) if not la[m] and units[m][1] not in known]
        full.append(n)
    sung = []
    for k, n in enumerate(full):
        if k == 0:
            m = n
            while m and la[m - 1]:
                m -= 1
            sung += range(m, n)
        sung.append(n)
        m = n + 1
        while m < len(units) and la[m]:
            sung.append(m)
            m += 1
    # Back to rows: phrases of one written row that follow each other stay together.
    out, prev = [], None
    for n in sung:
        row, p = units[n]
        p = p or SOUND
        if prev is not None and n == prev + 1 and units[prev][0] == row:
            out[-1].append(p)
        else:
            out.append([p])
        prev = n
    lines = [" ".join(x) for x in out]
    plain = [" ".join(p or SOUND for m, p in units if m == r) for r in dict.fromkeys(m for m, _ in units)]
    changes = []
    # Counted by phrase: a row that was only split is no change.
    old, new = ([p for x in rows for p in x.split() if p != SOUND and not VOCABLES.fullmatch(p)] for rows in (plain, lines))
    more = {p: new.count(p) - old.count(p) for p in dict.fromkeys(old + new)}
    added, gone = [p for p, c in more.items() if c > 0], [p for p, c in more.items() if c < 0]

    def some(xs):
        return "、".join(f"「{x}」" for x in xs[:3]) + (f"等 {len(xs)} 句" if len(xs) > 3 else "")
    if added:
        changes.append("这个录音里多唱了，已按实际补上：" + some(added))
    if gone:
        changes.append("这个录音里没有听到，已去掉：" + some(gone))
    same = old == new
    if not added and not gone and not same:
        changes.append("这个录音的顺序和歌词不同，已按实际演唱排好。")
    runs = []
    for t in loose:
        if words[t]:
            if runs and t == runs[-1][-1] + 1:
                runs[-1].append(t)
            else:
                runs.append([t])
    strange = ["".join(words[t] for t in r) for r in runs if len(r) >= 4]
    if strange:
        changes.append("听到歌词里没有的内容，会保留原声：" + some(strange))
    notes = {}
    for n, hits in path:
        wrong = [i for i, t in hits if apart(said[n][i], heard[t]) > .5] if said[n] else []
        if len(wrong) >= max(2, .25 * len(said[n] or [])):
            said_so = "".join(words[t] for _, t in hits)
            line = next((x for x in lines if units[n][1] in x.split()), None)
            if line:
                notes[line] = f"听起来像「{said_so}」，请核对"
    return dict(text=text if same else "\n".join(lines), changes=changes, notes=notes, fit=round(fit, 3))


def syllables(phrases):
    from pypinyin import lazy_pinyin
    return [s for p in phrases for s in lazy_pinyin(p)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("lyrics", "heard", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    rows = [r for x in json.loads(a.heard.read_text(encoding="utf-8")) for r in x["rows"]]
    result = arrange(a.lyrics.read_text(encoding="utf-8-sig"), rows, syllables)
    a.out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"听到的内容有 {result['fit']:.0%} 能对上歌词；", "；".join(result["changes"]) or "顺序和遍数一致")
