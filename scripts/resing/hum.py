"""Syllable grid of a vocal stem without any lyrics: where each syllable starts, how long it is, how it sounds.

Used when no lyrics can be found and listening is unreliable. A free syllable loop runs over the frame scores
of the alignment model; the result is grouped into lines at the breaths and timed by auto_timeline as usual.
"""
import argparse
import json
from pathlib import Path
import librosa
import numpy as np

ENTRY = 15.      # price of one more syllable
BARE = 10.       # extra price when it starts without a consonant, or a held vowel is cut in two
VOWEL = .11      # shortest vowel in seconds
BREATH = .28     # a silence this long ends a phrase


def grid(aligner, logits, edge_logits, entry=ENTRY, bare=BARE, voiced=None):
    """[(start, end, toneless pinyin)] of the best free sequence of syllables."""
    ids, sec = aligner.vocab["vocab"], aligner.hop / aligner.sr
    phones = Path("soulxsinger/utils/phoneme/phone_set.json")  # only syllables the singing model knows
    sings = set(json.loads(phones.read_text())) if phones.exists() else None
    pairs = {tuple(v): k for k, v in aligner.words.items() if len(v) in (1, 2) and all("zh/" + x in ids for x in v)
             and (sings is None or any(f"zh_{k}{t}" in sings for t in range(1, 6)))}
    finals = sorted({k[-1] for k in pairs})
    firsts = sorted({k[0] for k in pairs if len(k) == 2})
    ok = np.array([[(c, v) in pairs for v in finals] for c in firsts])
    alone = np.array([(v,) in pairs for v in finals])
    use = [ids["zh/" + x] for x in firsts + finals] + [ids["SP"]]
    everything = sorted({i for k, i in ids.items() if k.startswith("zh/")} | {ids["SP"]})
    logp = logits[use] - np.logaddexp.reduce(logits[everything], 0)
    C, V, T = len(firsts), len(finals), logits.shape[1]
    nv, nc = max(2, round(VOWEL / sec)), 2
    p = 1 / (1 + np.exp(-edge_logits))
    p = np.clip(p + np.r_[0, p[:-1]], 1e-6, 1 - 1e-6)
    new, stay = np.log(p), np.log(1 - p)
    con, vow, sil = np.full((nc, C), -1e9), np.full((nv, V), -1e9), 0.
    back = []
    for t in range(T):
        pc, pv, ps = logp[:C, t], logp[C:C + V, t], logp[-1, t]
        end = vow[-1] + new[t]
        k = int(end.argmax())
        free = [(end[k], ("v", k)), (sil + new[t], ("s",))]
        best, frm = max(free, key=lambda x: x[0])
        c2, v2 = np.empty_like(con), np.empty_like(vow)
        c2[0] = best - entry + pc
        for j in range(1, nc):
            c2[j] = con[j - 1] + stay[t] + pc
        hold_c = con[-1] + stay[t] + pc
        ch = hold_c > c2[-1]
        c2[-1] = np.where(ch, hold_c, c2[-1])
        via = np.where(ok, con[-1][:, None], -1e9)
        who = via.argmax(0)
        from_c = via.max(0) + new[t]
        # a vowel right after another one: the same vowel again is no new syllable
        others = np.where(np.arange(V) == k, np.where(sil > np.partition(end, -2)[-2], sil + new[t], np.partition(end, -2)[-2]), best)
        second = int(np.argsort(end)[-2])
        src = [(("s",) if sil + new[t] > end[second] else ("v", second)) if v == k and frm[0] == "v" else frm for v in range(V)]
        direct = np.where(alone, np.where((np.arange(V) == k) & (frm[0] == "v"), others, best) - entry - bare, -1e9)
        v2[0] = np.maximum(from_c, direct) + pv
        for j in range(1, nv):
            v2[j] = vow[j - 1] + stay[t] + pv
        hold_v = vow[-1] + stay[t] + pv
        vh = hold_v > v2[-1]
        v2[-1] = np.where(vh, hold_v, v2[-1])
        s_from = end[k] > sil + stay[t]
        s2 = max(end[k], sil + stay[t]) + ps
        back.append((frm, ch, who, from_c >= direct, src, vh, s_from, k))
        con, vow, sil = c2, v2, s2
    out = []
    state = ("s",) if sil > vow[-1].max() else ("v", nv - 1, int(vow[-1].argmax()))
    stop = T
    for t in range(T - 1, -1, -1):
        frm, ch, who, by_c, src, vh, s_from, k = back[t]
        go = lambda x: ("s",) if x[0] == "s" else ("v", nv - 1, x[1])
        if state[0] == "s":
            if s_from:
                state, stop = ("v", nv - 1, k), t
        elif state[0] == "v":
            _, j, v = state
            if j == 0:
                if by_c[v]:
                    state = ("c", nc - 1, int(who[v]), v, t)
                else:
                    out.append((t, stop, t, pairs[(finals[v],)]))
                    state, stop = go(src[v]), t
            elif not (j == nv - 1 and vh[v]):
                state = ("v", j - 1, v)
        else:
            _, j, c, v, on = state
            if j == 0:
                out.append((t, stop, on, pairs[(firsts[c], finals[v])]))
                state, stop = go(frm), t
            elif not (j == nc - 1 and ch[c]):
                state = ("c", j - 1, c, v, on)
    out = [(a * sec, b * sec, v * sec, w) for a, b, v, w in out[::-1]]
    if voiced is not None:
        out = [x for x in out if voiced[round(x[2] * len(voiced) / (T * sec)):max(round(x[2] * len(voiced) / (T * sec)) + 1, round(x[1] * len(voiced) / (T * sec)))].mean() > .5]
    return out


def lines(found, most=12):
    """Phrases end at breaths; a long run without one is cut at its longest syllable."""
    rows = [[found[0]]] if found else []
    for a, b in zip(found, found[1:]):
        if b[0] - a[1] >= BREATH:
            rows.append([])
        rows[-1].append(b)
    out = []
    while rows:
        r = rows.pop(0)
        if len(r) <= most:
            out.append(r)
            continue
        k = max(range(3, len(r) - 3), key=lambda i: r[i][1] - r[i][0] + 2 * (r[i + 1][0] - r[i][1])) + 1
        rows[:0] = [r[:k], r[k:]]
    merged = []
    for r in out:  # a single stray syllable joins its neighbour when close
        if merged and (len(r) < 3 or len(merged[-1]) < 3) and r[0][0] - merged[-1][-1][1] < .6 and len(r) + len(merged[-1]) <= most:
            merged[-1] += r
        else:
            merged.append(list(r))
    return merged


if __name__ == "__main__":
    from hfa_align import Aligner
    import align_core as core
    ap = argparse.ArgumentParser()
    for name in ("model", "vocals", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    from auto_timeline import extract
    al = Aligner(a.model)
    wav = librosa.load(a.vocals, sr=al.sr, mono=True)[0]
    rows = lines(grid(al, *al.posteriors(wav), voiced=core.voiced_mask(wav, al.sr)))
    marks = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄黄宇宙洪荒日月盈昃星宿列张寒来暑往秋收冬藏"
    given = ([[marks[i % len(marks)] * len(r)] for i, r in enumerate(rows)], [x[3] + "1" for r in rows for x in r])
    song = extract(a.model, a.vocals, "", given=given)
    a.out.write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
    print("通过" if song["passed"] else "未通过", len(song["lines"]), "句", sum(len(x["chars"]) for x in song["lines"]), "个音节", song["problems"][:3])
