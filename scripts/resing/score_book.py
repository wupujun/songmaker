"""A song kept as a score that is changed one line at a time; every version stays and can be returned to.

    run.py score_book write <book> <draft.json> <guide vocals.wav> <backing.wav> <voice prompt folder>
    run.py score_book line  <book> <line> --words= --notes= --beats= --move=0
    run.py score_book again <book> <line>
    run.py score_book voice <book> <voice prompt folder> --middle

The sound of a line is stored under a digest of its score, so only lines that changed are sung again. The backing is one
fixed recording and is never touched. A version is v<n>.json (score and what changed) and v<n>.mp3; `head` names the
current one. Runs in the SoulX-Singer folder.
"""
import argparse
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path
import librosa
import numpy as np
import score_meta
import score_notes as sn
import score_style as style
import soundfile as sf
from pypinyin import Style, lazy_pinyin

SR, SEED, ROOM = 44100, 1267, .8  # ROOM: fixed gain of the mix, so that no limiter has to touch the rest of the song
FFMPEG = str(Path.home() / ".local/bin/ffmpeg")


def read(book, n=None):
    n = int((book / "head").read_text()) if n is None else n
    return json.loads((book / f"v{n}.json").read_text(encoding="utf-8"))


def digest(line, song):
    own = [(c["text"], c["pinyin"], round(c["start"], 4), round(c["end"], 4),
            [(round(x["start"], 4), round(x["end"], 4), x["midi"]) for x in c["notes"]]) for c in line["chars"]]
    more = [line["take"]] if line.get("take") else []
    if "real" in line["chars"][0]:
        more += [line.get("by", "melody"), [c["real"] for c in line["chars"]]]
    return hashlib.sha256(json.dumps([own, song["voice"], line["goal"], SEED, *more], ensure_ascii=False).encode()).hexdigest()[:16]


def tune(wav, sr, line, start):
    """Share of the sung time within a semitone of the score."""
    f0, voiced, _ = librosa.pyin(librosa.resample(wav, orig_sr=sr, target_sr=16000), sr=16000, fmin=80, fmax=1000, frame_length=1024, hop_length=160)
    t, good = start + np.arange(len(f0)) * .01, []
    for n in (n for c in line["chars"] for n in c["notes"]):
        m = (t >= n["start"] + .06) & (t < n["end"] - .03) & voiced
        good += list(abs(librosa.hz_to_midi(f0[m]) - n["midi"]) <= 1)
    return float(np.mean(good)) if good else 0.


def sing(book, song):
    """(voice, mix, numbers of the lines sung now, share in tune of each line). Lines sung before are only read."""
    store = book / "lines"
    store.mkdir(exist_ok=True)
    score_meta.phrases = lambda lines, *a: [[x] for x in lines]  # one segment for each line, always
    lines = [style.sung(x) for x in song["lines"]]
    for x, y in zip(lines, lines[1:]):  # moved starts never overlap
        x["chars"][-1]["end"] = x["end"] = min(x["end"], y["start"])
    metas = score_meta.segments(dict(passed=True, lines=lines), song["seconds"], inner=False)
    names = [digest(x, song) for x in song["lines"]]
    todo = [i for i, n in enumerate(names) if not (store / f"{n}.json").exists()]
    if todo:
        import torch
        from omegaconf import OmegaConf
        from soulxsinger.models.soulxsinger import SoulXSinger
        from soulxsinger.utils.data_processor import DataProcessor
        cfg = OmegaConf.load("config.yaml")
        model = SoulXSinger(cfg)
        model.load_state_dict(torch.load("model.pt", weights_only=False, map_location="cpu", mmap=True)["state_dict"])
        model.half()
        model.mel.float()
        model.eval().to("cuda")
        data = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                             phoneset_path="soulxsinger/utils/phoneme/phone_set.json", device="cuda")
        voice = Path(song["voice"])
        phrase = json.loads((voice / "prompt.json").read_text(encoding="utf-8"))[0]
        if any("real" in song["lines"][i]["chars"][0] for i in todo):
            phrase["f0"] = " ".join(f"{v:.1f}" for v in style.hertz(style.ears()(librosa.load(voice / "prompt.wav", sr=24000)[0])))
            pitch, loud = style.curves(song["lines"], song["seconds"])
        prompt = data.process(phrase, str(voice / "prompt.wav"))
        for n, i in enumerate(todo, 1):
            print(f"重唱 {n}/{len(todo)}", flush=True)
            line, m, free = song["lines"][i], dict(metas[i]), "real" in song["lines"][i]["chars"][0]
            start = m["time"][0] / 1000
            if free:
                a, b = style.frame(start), style.frame(m["time"][1] / 1000) + 2
                m["f0"] = " ".join(f"{v:.1f}" for v in style.hertz(pitch[a:b]))
            for again in range(4):  # half precision now and then gives sound that is not a number
                torch.manual_seed(SEED + again * 31 + line.get("take", 0) * 1009)
                with torch.no_grad():
                    x = model.infer(dict(prompt=prompt, target=data.process(dict(m), None)), auto_shift=False, pitch_shift=0,
                                    n_steps=cfg.infer.n_steps, cfg=cfg.infer.cfg, control=line.get("by", "melody") if free else "score", use_fp16=True).squeeze().cpu().numpy()
                if np.isfinite(x).all():
                    break
            else:
                raise ValueError("演唱模型算出了无效的声音，请重试。")
            if free:
                x = style.follow(x.astype(np.float32), 24000, loud[a:b])
            x = librosa.resample(score_meta.tame(x.astype(np.float32), 24000, song["hiss"]), orig_sr=24000, target_sr=SR)
            if not free:
                x = x * 10 ** ((line["goal"] - score_meta.loudness(x, SR, line["start"] - start, line["end"] - start)) / 20)
            sf.write(store / f"{names[i]}.wav", x, SR, subtype="FLOAT")
            (store / f"{names[i]}.json").write_text(json.dumps(dict(start=start, core=m["core"], tune=round(tune(x, SR, lines[i], start), 3))))
    infos = [json.loads((store / f"{n}.json").read_text()) for n in names]
    back = sf.read(book / song.get("backing", "backing.wav"), dtype="float32", always_2d=True)[0]
    lead, _ = score_meta.join([(i["start"], sf.read(store / f"{n}.wav", dtype="float32")[0], i["core"]) for i, n in zip(infos, names)], SR, len(back))
    mix = (back + lead[:, None]) * ROOM
    return lead, mix * min(1., .98 / float(abs(mix).max())), [i + 1 for i in todo], [i["tune"] for i in infos]


def beats(seconds, song):
    return round(seconds / (60 / song["bpm"]) * 8) / 8


def cells(line, song):
    """A line back in beats, with its rests: what score_notes.parse reads."""
    out, last = [], None
    for c in line["chars"]:
        if last is not None and beats(c["start"] - last, song) > 0:
            out.append((None, [(0, beats(c["start"] - last, song))]))
        out.append((c["text"], [(n["midi"], max(.125, beats(n["end"] - n["start"], song))) for n in c["notes"]]))
        last = c["end"]
    return out


def sheet(song):
    key, rows = sn.NAMES.index(song["key"]), []
    for x in song["lines"]:
        row = cells(x, song)
        notes, sizes = sn.write(row, key)
        at = beats(x["start"] - song["first"], song)
        bars = range(int(at // 4), int((at + sn.length(row) - .01) // 4) + 1)
        rows.append(dict(words=x["text"], notes=notes, beats=sizes, bar=int(at // 4) + 1, beat=at % 4 + 1, source=x.get("source", ""),
                         chords=[song["chords"][b] for b in bars if 0 <= b < len(song["chords"])]))
    return rows


def chars(row, start, song, old=()):
    """Characters with readings, notes and seconds. A character that stays keeps its reading."""
    phones = set(json.loads(Path("soulxsinger/utils/phoneme/phone_set.json").read_text(encoding="utf-8")))
    words, beat, t, out = "".join(c for c, _ in row if c), 60 / song["bpm"], start, []
    said = iter(zip(words, lazy_pinyin(words, style=Style.TONE3, neutral_tone_with_five=True)))
    for c, notes in row:
        if c is None:
            t += sum(s for _, s in notes) * beat
            continue
        made = []
        for m, s in notes:
            made.append(dict(start=round(t, 4), end=round(t + s * beat, 4), midi=int(m)))
            t += s * beat
        k, (_, p) = len(out), next(said)
        if len(old) == len(words) and old[k]["text"] == c:
            p = old[k]["pinyin"]
        reading = score_meta.known_reading(p, p, phones)
        if not reading:
            raise ValueError(f"演唱模型不认识“{c}”的读音 {p}，请换一个字。")
        if not 38 <= min(n["midi"] for n in made) <= max(n["midi"] for n in made) <= 84:
            raise ValueError(f"“{c}”的音太高或太低，唱不了。")
        out.append(dict(text=c, pinyin=reading, start=made[0]["start"], end=made[-1]["end"], notes=made))
    return out


def clashes(line, song):
    """Held notes that are not in the chord under them."""
    out, bar = [], 240 / song["bpm"]
    for c in line["chars"]:
        n = c["notes"][-1]
        b = int((n["start"] + .05 - song["first"]) // bar)
        if n["end"] - n["start"] >= 60 / song["bpm"] * .95 and 0 <= b < len(song["chords"]) and n["midi"] % 12 not in sn.tones(song["chords"][b]):
            out.append(f"“{c['text']}”的 {sn.number(n['midi'], sn.NAMES.index(song['key']))} 不在第 {b + 1} 小节的和弦 {song['chords'][b]} 里，可能和伴奏打架")
    return out


def save(book, song, change, parent=None):
    began = time.time()
    n = max((int(f.stem[1:]) for f in book.glob("v*.json")), default=-1) + 1
    lead, mix, todo, tunes = sing(book, song)
    song = dict(song, version=n, parent=parent and parent["version"], change=change, made=time.strftime("%Y-%m-%d %H:%M:%S"), sung=todo, tune=tunes, sheet=sheet(song))
    if parent:
        old, before, _, _ = sing(book, parent)
        where = np.flatnonzero((mix != before).any(1)) / SR
        song["differs"] = [round(float(where[0]), 2), round(float(where[-1]), 2)] if len(where) else []
        song["same"] = round(float((mix == before).all(1).mean()), 4)
    tmp = book / "new.wav"
    sf.write(tmp, mix, SR, subtype="PCM_24")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(tmp), "-b:a", "256k", str(book / f"v{n}.mp3")], check=True)
    tmp.unlink()
    song["took"] = round(time.time() - began, 1)
    (book / f"v{n}.json").write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
    (book / "head").write_text(str(n))
    print(f"版本 {n}：{change}；唱了第 {todo} 句，{song['took']} 秒；与上一版不同的地方 {song.get('differs')}", flush=True)


def rests(back, guide, sung, long=4., near=.6, fade=.3):
    """The backing with what the stem model took for a voice in long gaps between the lines: a flute or a hum there."""
    ends = sorted(sung)
    out, n = back.copy(), min(len(back), len(guide))
    for (_, a), (b, _) in zip(ends, ends[1:]):
        if b - a < long:
            continue
        i, j, h = int((a + near) * SR), min(n, int((b - near) * SR)), int(fade * SR)
        g = np.ones(j - i, dtype=np.float32)
        g[:h], g[-h:] = np.linspace(0, 1, h), np.linspace(1, 0, h)
        out[i:j] += guide[i:j] * g[:, None]
    return out


def begin(a):
    a.book.mkdir(parents=True, exist_ok=True)
    draft = json.loads(a.draft.read_text(encoding="utf-8"))
    guide, back = (sf.read(f, dtype="float32", always_2d=True)[0] for f in (a.vocals, a.backing))
    key, beat, ear = sn.NAMES.index(draft["key"]), 60 / draft["bpm"], guide.mean(1)
    cap = score_meta.hiss(librosa.resample(ear, orig_sr=SR, target_sr=24000), 24000)
    back = rests(back, guide, [(x["guide"][0][0], x["guide"][-1][1]) for x in draft["lines"] if x.get("guide")])
    n = len(versions(a.book))  # a new guide in an old book: the old versions keep their own backing
    name = f"backing{n}.wav" if n else "backing.wav"
    sf.write(a.book / name, back, SR, subtype="FLOAT")
    song = dict(key=draft["key"], bpm=draft["bpm"], seconds=len(back) / SR, first=draft["zero"], chords=draft["chords"], voice=str(a.voice), backing=name,
                hiss=float(np.percentile(cap[np.isfinite(cap)], 90)), left=draft["left"], lines=[])
    for x in draft["lines"]:
        cs = chars(sn.parse(x["words"], x["notes"], x["beats"], key), draft["zero"] + x["start"] * beat, song)
        song["lines"].append(dict(text=x["words"], start=cs[0]["start"], end=cs[-1]["end"], chars=cs, source=x["source"],
                                  goal=float(score_meta.loudness(ear, SR, cs[0]["start"], cs[-1]["end"]))))
    if any(x.get("guide") for x in draft["lines"]):
        listen(song, a.vocals, [x.get("guide") for x in draft["lines"]], [x.get("like") for x in draft["lines"]])
    usual = float(np.median([x["goal"] for x in song["lines"]]))
    for x in song["lines"]:  # where the guide was silent or only hummed, an ordinary level
        x["goal"] = round(x["goal"] if x["goal"] > usual - 5 else usual - 2, 2)
    save(a.book, song, a.title)


def edit(a, old):
    song = copy.deepcopy(old)
    if not 1 <= a.line <= len(song["lines"]):
        raise ValueError("没有这一句。")
    line, was, key, i = song["lines"][a.line - 1], sheet(old)[a.line - 1], sn.NAMES.index(song["key"]), a.line - 1
    if a.do == "again":
        line["take"] = max(line.get("take", 0), *(x["lines"][i].get("take", 0) for x in versions(a.book) if len(x["lines"]) > i)) + 1
        save(a.book, song, f"第 {a.line} 句“{line['text']}”谱子不变，再唱一次", old)
        return
    words, notes, sizes = a.words or was["words"], a.notes or was["notes"], a.beats or was["beats"]
    row, beat = sn.parse(words, notes, sizes, key), 60 / song["bpm"]
    fresh = chars(row, round(line["start"] + a.move * beat, 4), song, line["chars"])
    done, (new_notes, new_beats) = [], sn.write(row, key)
    words = "".join(c for c, _ in row if c)
    if words != was["words"]:
        done.append(f"词 {was['words']} → {words}")
    if new_notes != was["notes"]:
        done.append(f"音 {was['notes']} → {new_notes}")
    if new_beats != was["beats"]:
        done.append(f"拍 {was['beats']} → {new_beats}")
    if a.move:
        done.append(f"整句{'推后' if a.move > 0 else '提前'} {abs(a.move):g} 拍")
    if not done:
        raise ValueError("这一句还没有改动。")
    before = song["lines"][i - 1]["end"] if i else 0
    after = song["lines"][i + 1]["start"] if i + 1 < len(song["lines"]) else song["seconds"] - .2
    over = max(before - fresh[0]["start"], 0), max(fresh[-1]["end"] - after, 0)
    if max(over) > .02:
        side, gap = ("上一句", over[0]) if over[0] > over[1] else ("下一句", over[1])
        raise ValueError(f"改完会和{side}重叠约 {gap / beat:.2g} 拍，请缩短一点，或者移动整句。")
    if style.carry(line["chars"], fresh):
        line["by"] = "score" if words != was["words"] else line.get("by", "melody")
    line.update(text=words, chars=fresh, start=fresh[0]["start"], end=fresh[-1]["end"])
    song["warn"] = clashes(line, song) if new_notes != was["notes"] or new_beats != was["beats"] or a.move else []
    save(a.book, song, f"第 {a.line} 句：" + "；".join(done), old)


def trim(line, song):
    """Shorten the held end of a line on the grid to what was really sung."""
    c, step = line["chars"][-1], 15 / song["bpm"]
    n = c["notes"][-1]
    end = c["start"] + max(1, round((c["real"]["end"] - c["start"]) / step)) * step
    if end < c["end"] - step / 2 and end > n["start"] + step / 2:
        c["end"] = n["end"] = line["end"] = round(end, 4)


def listen(song, vocals, guides, likes=()):
    """Write into the score how the guide sang. guides: for each line [start, end, lead, bend] of its characters, or None.
    likes: for each line the number of the line whose way of singing it borrows, or None."""
    x = librosa.load(vocals, sr=24000)[0]
    f0, db = style.ears()(x), style.level(x, 24000)
    n = min(len(f0), len(db))
    for line, guide in zip(song["lines"], guides):
        if guide and len(guide) == len(line["chars"]):
            style.measure(line["chars"], guide, f0[:n], db[:n])
    for line, like in zip(song["lines"], likes):
        if like is not None and style.carry(song["lines"][like]["chars"], line["chars"]) and line["text"] != song["lines"][like]["text"]:
            line["by"] = "score"
    for line, guide in zip(song["lines"], guides):
        if guide and "real" in line["chars"][0]:
            trim(line, song)


def restyle(a, old):
    song = copy.deepcopy(old)
    listen(song, a.vocals, json.loads(a.guides.read_text(encoding="utf-8")))
    song["warn"] = []
    save(a.book, song, "唱法照初版：每个字的起止、停顿、轻重和滑音", old)


def versions(book):
    return [json.loads(f.read_text(encoding="utf-8")) for f in book.glob("v*.json")]


def revoice(a, old):
    song = copy.deepcopy(old)
    lines = {i: dict(cells=[(c["text"], [(n["midi"], beats(n["end"] - n["start"], song)) for n in c["notes"]]) for c in x["chars"]]) for i, x in enumerate(song["lines"])}
    shift = sn.octave(lines, a.middle)
    for n in (n for x in song["lines"] for c in x["chars"] for n in c["notes"]):
        n["midi"] += shift
    for r in (c["real"] for x in song["lines"] for c in x["chars"] if "real" in c):
        r["f0"] = [f + 100 * shift if f else 0 for f in r["f0"]]
    song.update(voice=str(a.voice), warn=[])
    save(a.book, song, f"换成「{a.name}」的声音" + (f"，旋律{'升高' if shift > 0 else '降低'}八度" if shift else ""), old)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    for do, names in (("write", ("draft", "vocals", "backing", "voice")), ("line", ()), ("again", ()), ("voice", ("voice",)), ("style", ("vocals", "guides"))):
        p = sub.add_parser(do)
        p.add_argument("book", type=Path)
        for x in names:
            p.add_argument(x, type=Path)
        if do == "write":
            p.add_argument("--title", default="锁定的底稿")
        if do in ("line", "again"):
            p.add_argument("line", type=int)
        if do == "line":
            for x in ("words", "notes", "beats"):
                p.add_argument("--" + x, default="")
            p.add_argument("--move", type=float, default=0)
        if do == "voice":
            p.add_argument("--middle", type=float, default=0)
            p.add_argument("--name", default="")
    a = ap.parse_args()
    if a.do == "write":
        begin(a)
    elif a.do == "voice":
        revoice(a, read(a.book))
    elif a.do == "style":
        restyle(a, read(a.book))
    else:
        edit(a, read(a.book))
