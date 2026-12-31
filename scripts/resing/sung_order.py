"""Published lyrics put in the order that was really sung, with every repeat, using what was heard.

sung(heard text, published lines) -> (lines, words heard that no published line explains)
"""
import re

GAP, NEW, HEARD = .6, .6, .05  # a word too many or too few; starting a line; a heard word nothing published explains


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace('’', "'"))


def like(a, b):
    if a == b:
        return 1.
    x, y = a.strip("'"), b.strip("'")
    n = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    return .5 if n >= 3 and n >= .6 * max(len(x), len(y)) else -.4


def sung(heard, lines, least=.2):
    h, seen, L = words(heard), set(), []
    for l in lines:
        w = tuple(words(l))
        if w and w not in seen:
            seen.add(w)
            L.append((l.strip(), w))
    n = len(h)
    best, back = [0.] + [-1e9] * n, [None] * (n + 1)
    ends = [[] for _ in range(n + 1)]
    for i in range(n + 1):
        if i and best[i - 1] + HEARD > best[i]:  # one heard word on its own
            best[i], back[i] = best[i - 1] + HEARD, (i - 1, None)
        if i == n:
            break
        for k, (_, w) in enumerate(L):  # this line starts at word i
            row = [best[i] - NEW - GAP * q for q in range(len(w) + 1)]
            for j in range(i + 1, min(n, i + len(w) + 4) + 1):
                new = [row[0] - GAP]
                for q in range(1, len(w) + 1):
                    new.append(max(row[q - 1] + like(h[j - 1], w[q - 1]), row[q] - GAP, new[q - 1] - GAP))
                row = new
                if row[-1] - best[i] >= least * len(w) - NEW and row[-1] > best[j]:
                    best[j], back[j] = row[-1], (i, k)
    out, spans, j = [], [], n
    while j:
        i, k = back[j]
        if k is None and out and out[-1][0] is None:
            out[-1][1].insert(0, h[i])
        else:
            out.append([None, [h[i]]] if k is None else [k, []])
            spans.append((i, j))
        j = i
    out, spans, text, left = out[::-1], spans[::-1], [], []
    order = [tuple(words(l)) for l in lines if words(l)]
    for at, ((k, extra), (i, j)) in enumerate(zip(out, spans)):
        if k is None:  # heard too badly to match: the published line that stands in this very place, if it is as long
            prev, after = (L[out[q][0]][1] if 0 <= q < len(out) else None for q in (at - 1, at + 1))
            fits = [w for q, w in enumerate(order) if (q and order[q - 1] == prev or q + 1 < len(order) and order[q + 1] == after)
                    and w not in (prev, after) and len(extra) >= (3 if q and q + 1 < len(order) and (order[q - 1], order[q + 1]) == (prev, after) else 4) and .6 <= len(extra) / len(w) <= 1.6]
            if fits:
                text.append(next(l for l, w in L if w == max(fits, key=lambda f: sum(any(like(e, x) > 0 for e in extra) for x in f) / len(f))))
            else:
                left.append(' '.join(extra))
        else:
            line, w = L[k]
            if len(w) <= 5 and like(h[i], w[0]) < 0 and like(h[i], w[1]) > 0:  # "But I touched you" sung without its first word
                line = re.sub(r"^\W*[\w'’]+\W+", '', line)
            text.append(line)
    return text, left
