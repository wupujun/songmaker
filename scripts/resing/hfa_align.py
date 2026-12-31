"""Lyric timeline from a vocal stem with HubertFA (ONNX). Needs no manual anchors.

Run with the Seed-VC environment and PYTHONPATH=data/models/hubertfa/pydeps:data/models/soulx/pydeps
"""
import json
from pathlib import Path
import librosa
import numpy as np
import align_core as core
from english import names

# Mandarin yong is sung as yu + ng, which the model labels with its yu phones.
ALIKE = {"zh/y": ["zh/y0"], "zh/iong": ["zh/v", "zh/vn"]}

# Readings the audio decides between; dictionaries often guess these wrong in lyrics.
READINGS = {"着": "zhe5 zhao2 zhuo2", "长": "chang2 zhang3", "还": "hai2 huan2", "了": "le5 liao3",
            "得": "de5 dei3", "地": "di4 de5", "的": "de5 di4", "都": "dou1 du1", "行": "xing2 hang2",
            "重": "chong2 zhong4", "乐": "le4 yue4", "觉": "jue2 jiao4", "曾": "ceng2 zeng1",
            "藏": "cang2 zang4", "朝": "chao2 zhao1", "调": "diao4 tiao2", "弹": "tan2 dan4",
            "传": "chuan2 zhuan4", "落": "luo4 la4", "散": "san4", "薄": "bo2 bao2"}


class Aligner:
    def __init__(self, folder, threads=8):
        import onnxruntime as ort
        self.dir = Path(folder)
        self.vocab = json.loads((self.dir / "vocab.json").read_text(encoding="utf-8"))
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))["mel_spec_config"]
        self.sr, self.hop = cfg["sample_rate"], cfg["hop_size"]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(self.dir / "model.onnx"), opt, providers=["CPUExecutionProvider"])
        self.words = {}
        for row in (self.dir / self.vocab["dictionaries"]["zh"]).read_text(encoding="utf-8").splitlines():
            if row.strip():
                k, v = row.split("\t")
                self.words[k] = v.split()

    def posteriors(self, wav, window=20., margin=2.5):
        """Frame logits for the whole song from overlapping windows; margins are discarded."""
        total = len(wav) // self.hop
        size, keep = int(window * self.sr / self.hop), int((window - 2 * margin) * self.sr / self.hop)
        pad = (size - keep) // 2
        x = np.pad(wav, (pad * self.hop, size * self.hop))
        ph, edge = [], []
        for at in range(0, total, keep):
            part = x[at * self.hop:(at + size) * self.hop].astype(np.float32)[None]
            out = dict(zip([o.name for o in self.net.get_outputs()], self.net.run(None, {"waveform": part})))
            ph.append(out["ph_frame_logits"][0][:, pad:pad + keep])
            edge.append(out["ph_edge_logits"][0][pad:pad + keep])
        return np.concatenate(ph, 1)[:, :total], np.concatenate(edge)[:total]

    @staticmethod
    def pinyin(lines):
        """One toned syllable per character, from the dictionary."""
        from pypinyin import Style, lazy_pinyin
        return [s for x in lines for p in x
                for s in lazy_pinyin(p, style=Style.TONE3, neutral_tone_with_five=True)]

    def hear(self, lines, chars, readings, logits, margin=.15):
        """Replace a reading when another one fits the sung character clearly better."""
        ids, readings = self.vocab["vocab"], list(readings)
        z = logits - np.logaddexp.reduce(logits, 0)
        for i, c in enumerate(chars):
            options = READINGS.get(c["text"], "").split()
            if len(options) < 2:
                continue
            a = round((chars[i - 1]["vowel"] + .1 if i else c["start"]) * self.sr / self.hop)
            a = max(a, round((c["start"] - .3) * self.sr / self.hop))
            b = max(a + 20, round(min(c["end"], c["start"] + .8) * self.sr / self.hop))

            def fit(reading):
                own = [ids["zh/" + p] for p in self.words[reading[:-1]]]
                before = [ids["zh/" + p] for p in self.words[readings[i - 1][:-1]]][-1:] if i else []
                seq = [ids["SP"]] + before + [ids["SP"]] + own if before else [ids["SP"]] + own
                skip = [True, False, True] + [False] * len(own) if before else [True] + [False] * len(own)
                emit = z[seq, a:b].T
                first, last = core.viterbi(emit, skip)
                return sum(emit[f:e, k].sum() for k, (f, e) in enumerate(zip(first, last)) if f >= 0) / (b - a)
            scores = {r: fit(r) for r in options}
            best = max(scores, key=scores.get)
            if readings[i] not in scores:
                scores[readings[i]] = fit(readings[i])
            if best[:-1] != readings[i][:-1] and scores[best] - scores[readings[i]] > margin:
                readings[i] = best
        return readings

    def phones(self, lines, readings=None):
        readings = readings or self.pinyin(lines)
        ids = self.vocab["vocab"]
        states, optional, owner, carry, n = [ids["SP"]], [True], [-1], [False], 0
        for phrases in lines:
            for p in phrases:
                for _ in p:
                    if readings[n].startswith("en_"):
                        own, main = names(readings[n])
                    elif readings[n][:-1] in self.words:
                        own = ["zh/" + x if "zh/" + x in ids else x for x in self.words[readings[n][:-1]]]
                        main = len(own) - 1
                    else:
                        raise ValueError(f"对齐模型不认识“{_}”的读音。")
                    for k, name in enumerate(own):
                        states.append(ids[name])
                        optional.append(False)
                        owner.append(n)
                        carry.append(k == main)
                    states.append(ids["SP"])
                    optional.append(True)
                    owner.append(-1)
                    carry.append(False)
                    n += 1
        return np.array(states), np.array(optional), np.array(owner), np.array(carry)

    def align(self, lines, logits, edge_logits, vowel_min=.10, consonant_min=.02, edge_weight=1.,
              gap_cost=.3, drift_cost=2.5, other_cost=2., other_min=.3,
              readings=None, other=()):
        """Characters with times, and the passages found at the positions in `other`.

        Each position (just before that character) must hold sound that is not in the lyrics.
        """
        states, optional, owner, carry = self.phones(lines, readings)
        tongue = "en/" if readings and any(r.startswith("en_") for r in readings) else "zh/"
        # Silence, any sound, silence: owner -2 marks the passage outside the lyrics.
        for k in sorted(other, reverse=True):
            at = np.flatnonzero(owner == k)[0] if (owner == k).any() else len(owner)
            states, optional = np.insert(states, at, [states[0]] * 2), np.insert(optional, at, [False, True])
            owner, carry = np.insert(owner, at, [-2, -1]), np.insert(carry, at, [False] * 2)
        # Silence is free between phrases but costly inside one, so a character cannot
        # jump across an interlude to match backing vocals or bleed.
        ends = set(np.cumsum([len(p) for x in lines for p in x]) - 1)
        inside = np.array([o == -1 and i > 0 and owner[i - 1] >= 0 and owner[i - 1] not in ends
                           for i, o in enumerate(owner)])
        # The vowel of a character carries the note; both kinds of phone get a minimum duration.
        frames = np.where(owner == -2, round(other_min * self.sr / self.hop), np.where(owner < 0, 1, np.where(carry, round(vowel_min * self.sr / self.hop),
                                                 round(consonant_min * self.sr / self.hop))))
        inner = np.concatenate([np.arange(n) > 0 for n in frames])
        head = np.flatnonzero(~inner)
        states, optional, owner, carry, inside = (np.repeat(v, frames) for v in (states, optional, owner, carry, inside))
        ids = self.vocab["vocab"]
        alike = {ids[k]: [ids[x] for x in v if x in ids] for k, v in ALIKE.items() if k in ids}
        used = np.unique(np.r_[states, sum((alike.get(i, []) for i in set(states.tolist())), [])]).astype(int)
        z = logits[used]
        logp = z - np.logaddexp.reduce(z, 0)
        table = logp.copy()
        for i, others in alike.items():
            if i in used:
                k = np.searchsorted(used, i)
                table[k] = logp[np.r_[k, np.searchsorted(used, others)]].max(0)
        rows = np.searchsorted(used, states)
        emit = np.ascontiguousarray(table[rows].T, np.float32)  # a frame in one piece: much faster to walk
        emit[:, inside] -= gap_cost
        # Held vowels drift in singing (iu -> o, ang -> eng). The last unit of a character
        # accepts any vowel at a discount, so only a real onset starts the next character.
        vowels = [i for k, i in ids.items() if k.startswith(tongue) and k[3] in ("aeiou" if tongue == "en/" else "aeiouv")]
        everything = logits[sorted({i for k, i in ids.items() if k.startswith(tongue)} | {ids["SP"]})]
        drift = np.logaddexp.reduce(logits[vowels], 0) - np.logaddexp.reduce(everything, 0) - drift_cost
        tail = carry & np.r_[(owner[1:] != owner[:-1]) | ~carry[1:], True]
        emit[:, owner == -2] = -other_cost
        emit[:, tail] = np.maximum(emit[:, tail], drift[:, None])
        p = 1 / (1 + np.exp(-edge_logits))
        p = np.clip(p + np.r_[0, p[:-1]], 1e-6, 1 - 1e-6)
        first, last = core.viterbi(emit, optional, edge_weight * np.log(np.c_[1 - p, p]), inner)
        # Consonant onsets inside a held vowel mean sung syllables that the lyrics do not have.
        soft = [i for k, i in ids.items() if k.startswith(tongue) and i not in vowels]
        hard = logits[soft].max(0) > logits[vowels + [ids["SP"]]].max(0)
        found = [(a, b) for a, b in core.runs(hard, 1) if b - a >= 3]
        onsets = np.array([(a + b) / 2 for a, b in found])
        la = np.array([(logits[soft, a:b].sum(1).argmax() == soft.index(ids[tongue + "l"])) for a, b in found], bool)
        kept, spots = [], np.flatnonzero((owner == -2) & ~inner)
        for k, s in zip(sorted(other), spots):
            a, b = first[s], last[s + round(other_min * self.sr / self.hop) - 1]
            hit = (onsets > a) & (onsets < b)
            kept.append(dict(before=int(k), start=round(a * self.hop / self.sr, 4), end=round(b * self.hop / self.sr, 4),
                             onsets=int(hit.sum()), la=int(la[hit].sum())))
        readings = readings or self.pinyin(lines)
        sec, text = self.hop / self.sr, "".join("".join(x) for x in lines)
        out = []
        for i, char in enumerate(text):
            s = np.flatnonzero(owner == i)
            w = s[carry[s]]
            v = head[head <= w[-1]][-1]
            a, b = first[s[0]], last[s[-1]]
            # Score uses the vowel's own frames, so held notes do not hide a wrong match.
            plain = table[rows[v], first[v]:last[w[-1]]].astype(np.float32) - gap_cost * inside[v]
            conf = float(np.exp(plain.mean()))
            out.append(dict(text=char, start=round(a * sec, 4), end=round(b * sec, 4),
                            vowel=round(first[v] * sec, 4), score=round(conf, 3), pinyin=readings[i],
                            extra=int(((onsets > first[v] + 12) & (onsets < b - 8)).sum())))
        return out, kept
