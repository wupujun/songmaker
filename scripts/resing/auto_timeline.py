"""Vocal stem + lyrics -> checked line timeline and notes. No manual anchors, no synthesis.

Run inside the SoulX-Singer source folder with the Seed-VC environment.
Exit code 2 means the checks failed: the result is saved for diagnosis but must not be sung.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import librosa
import numpy as np
import align_core as core
from hfa_align import Aligner
from line_score import LIMIT, snap, transcribe


def settle(aligner, lines, spots, post, voiced, duration, readings=None, wav=None):
    """Align, then set aside sound that is not in the lyrics where a line got stretched over it.

    Passages that carry words of their own are marked `why`: the lyrics are incomplete there.
    """
    def problems(chars, kept):
        notes = [[dict(start=c["start"], end=c["end"], midi=60)] for c in chars]  # timing only
        return core.validate(lines, chars, notes, voiced, .01, duration, kept=kept)
    spots = set(spots)
    chars, kept = aligner.align(lines, *post, readings=readings, other=spots)
    bad = problems(chars, kept)
    tried, words = set(spots), {}

    def loud(found, chars):
        return [dict(k, level=round(core.level(wav, aligner.sr, k["start"], k["end"], chars), 1)) if wav is not None else k
                for k in found]
    def fits(chars, found):
        """Fewer problems first, then the better match of words and sound."""
        return -len(problems(chars, found)), float(np.log([max(c["score"], 1e-4) for c in chars]).sum())
    while more := core.beside(lines, chars, bad) - tried:
        # The sound may sit before or after the stretched phrase: compare, do not take the first that helps.
        trials = {k: aligner.align(lines, *post, readings=readings, other=spots | {k}) for k in more}
        at = max(trials, key=lambda k: fits(*trials[k]))
        tried |= more
        trial, found = trials[at]
        if len(problems(trial, found)) >= len(bad):
            continue
        found = loud(found, trial)
        if not core.wordless(next(k for k in found if k["before"] == at)):
            words[at] = "歌词没写"
        spots.add(at)
        tried -= more - {at}
        chars, kept, bad = trial, found, problems(trial, found)
        if len(spots) > len(lines):
            break
    # A phrase that starts after an interlude must not start in the faint sound of the interlude.
    first = np.cumsum([0] + [len(p) for x in lines for p in x])[:-1]
    for i in first.tolist():
        c = chars[i]
        if i in spots or c["score"] >= .03 or c["end"] - c["start"] < 1 or i and c["start"] - chars[i - 1]["end"] < 1:
            continue
        trial, found = aligner.align(lines, *post, readings=readings, other=spots | {i})
        found = loud(found, trial)
        new = next(k for k in found if k["before"] == i)
        if new.get("level", 0) < core.FAINT and trial[i]["score"] > 2 * c["score"] and len(problems(trial, found)) <= len(bad):
            spots.add(i)
            chars, kept = trial, found
    return chars, [dict(k, why=words[k["before"]]) if k["before"] in words else k for k in loud(kept, chars)]


def extract(model, vocals, text, log=print, given=None):
    """given: (lines, readings) for syllables that are not Chinese characters."""
    lines, spots = core.sung_lines(text) if given is None else (given[0], [])
    readings = given[1] if given else None
    if not lines:
        raise ValueError("没有可演唱的中文歌词。")
    t = time.time()
    aligner = Aligner(model)
    wav = librosa.load(vocals, sr=aligner.sr, mono=True)[0]
    voiced, duration = core.voiced_mask(wav, aligner.sr), len(wav) / aligner.sr
    post = aligner.posteriors(wav)
    chars, kept = settle(aligner, lines, spots, post, voiced, duration, readings, wav)
    heard = readings or aligner.hear(lines, chars, aligner.pinyin(lines), post[0])
    changed = [(c["text"], c["pinyin"], r) for c, r in zip(chars, heard) if c["pinyin"] != r]
    if changed:
        log("按实唱改正读音", changed)
        chars, kept = settle(aligner, lines, spots, post, voiced, duration, heard, wav)
    if kept:
        log("保留原声的段落", [(k["start"], k["end"]) for k in kept])
    log(f"对齐 {time.time() - t:.1f} 秒")
    t, total, every = time.time(), len(chars), lines
    ends = np.cumsum([len("".join(p)) for p in lines])
    long = {n: "太长" for n, b in enumerate(ends)
            if chars[b - 1]["end"] - chars[b - len("".join(lines[n]))]["start"] > LIMIT - 1}
    if long:
        lines, chars, _, kept = core.drop(lines, chars, [[]] * len(chars), kept, long)
        if len(chars) < total / 2:
            return dict(passed=False, problems=[dict(line=n, kind="字时长", detail="") for n in long], kept=[], dropped=[],
                        lines=[dict(text=" ".join(p), start=0., end=0., chars=[]) for p in every])
    notes, spare = transcribe(lines, chars, vocals)
    log(f"扒谱 {time.time() - t:.1f} 秒")
    where = np.repeat(np.arange(len(lines)), [len("".join(p)) for p in lines])
    empty = {i for i, n in enumerate(notes) if not n}
    if empty:
        chars, changed = core.repair_from_repeats(lines, chars, empty)
        if changed:
            log(f"自动重试第 {sorted(n + 1 for n in changed)} 句")
            fresh, extra = transcribe(lines, chars, vocals, only=changed, workers=min(4, len(changed)))
            for i in np.flatnonzero(np.isin(where, list(changed))):
                notes[i], spare[i] = fresh[i], extra[i]
    filled = [i for i, n in enumerate(notes) if not n and spare[i]]
    for i in filled:
        notes[i] = spare[i]
    if filled:
        log("用实测音高补音符", "".join(chars[i]["text"] for i in filled))
    for i, n in enumerate(notes):  # a very short last syllable: keep the pitch it is sung on
        c = chars[i]
        if not n and i and notes[i - 1] and where[i] == where[i - 1] and c["end"] - c["start"] < .3:
            notes[i] = [dict(start=c["start"], end=c["end"], midi=notes[i - 1][-1]["midi"], sung=None)]
            log("短字沿用前一个音", c["text"])
    for i in range(len(notes) - 2, -1, -1):  # a short first syllable (It's, the): the pitch it leads to
        c = chars[i]
        if given and not notes[i] and notes[i + 1] and where[i] == where[i + 1] and c["end"] - c["start"] < .3:
            notes[i] = [dict(start=c["start"], end=c["end"], midi=notes[i + 1][0]["midi"], sung=None)]

    def check(lines, chars, notes, kept):
        return core.validate(lines, chars, notes, voiced, .01, duration, kept=kept)
    problems = check(lines, chars, notes, kept)
    off = {p["line"] for p in problems if p["kind"] == "音高不符"}
    if off:
        log(f"按实测音高修正第 {sorted(n + 1 for n in off)} 句")
        notes = [snap(n) if where[i] in off else n for i, n in enumerate(notes)]
    lines, chars, notes, kept, problems = core.salvage(lines, chars, notes, kept, check, least=.5 * total / len(chars))
    for k in kept:
        if k.get("why"):
            log(f"保留原声 {k['start']:.1f}–{k['end']:.1f} 秒：{k['why']} {k.get('text', '')}")
    rows, i = [], 0
    for p in lines:
        k = len("".join(p))
        cs = [dict(c, notes=n) for c, n in zip(chars[i:i + k], notes[i:i + k])]
        rows.append(dict(text=" ".join(p), start=cs[0]["start"], end=cs[-1]["end"], chars=cs,
                         jianpu=" ".join("-".join(core.jianpu(n["midi"]) for n in c["notes"]) or "?" for c in cs)))
        i += k
    dropped = [n for n, p in enumerate(every) if not any(p is q for q in lines)]
    return dict(passed=not problems, problems=problems, kept=kept, lines=rows, dropped=dropped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("model", "vocals", "lyrics", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("输出文件已存在，请换一个文件名。")
    result = extract(a.model, a.vocals, a.lyrics.read_text(encoding="utf-8-sig"))
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("通过" if result["passed"] else "未通过")
    for p in result["problems"]:
        print(p["line"], p["kind"], p["detail"])
    sys.exit(0 if result["passed"] else 2)
