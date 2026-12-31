"""Change a song that was sung by "按歌写歌": words, single lines, the voice, the mix.

Every version keeps its own folder with all it is made of, so a change only redoes what it touches.
No torch here.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import jobs, resing
from .config import CFG, DATA_DIR, SEEDVC_DIR
from .gpu import freest_gpu
from .util import FFMPEG

HOME = DATA_DIR / "projects"
HAN = re.compile(r"[\u4e00-\u9fff]")
SHARED = re.compile(r"(seg\d+|vocals|backing|clean|lead)\.wav")  # never written in place, so versions may share them
ORIGINAL = "原唱音色"
MIX = dict(voice=100, backing=100, tempo=100, pitch=0)
OCTAVES = {"自动": None, "原调": 0, "低八度": -12, "高八度": 12}


def link(src, dst):
    if SHARED.fullmatch(Path(src).name):
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def folder(key):
    if not re.fullmatch(r"[0-9a-f]{32}", key or ""):
        raise ValueError("这首歌没有可修改的数据。")
    return HOME / key


def has(key):
    try:
        return (folder(key) / "project.json").is_file()
    except ValueError:
        return False


def read(key):
    if not has(key):
        raise ValueError("这首歌没有可修改的数据。")
    return json.loads((folder(key) / "project.json").read_text(encoding="utf-8"))


def write(home, data):
    tmp = home / "project.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(home / "project.json")


def keep(vocals, backing, original, song, sung, checked, lines):
    """Save all that a finished song is made of; returns its key.

    original: checked timeline of the words of the recording; song: the timeline that was sung;
    sung: folder with part1; checked: folder with clean.wav, report.json and perhaps faults.json.
    """
    timeline = json.loads(Path(song).read_text(encoding="utf-8"))
    if len(lines) != len(timeline["lines"]):
        raise ValueError("歌词句数和时间线不同。")
    key = uuid4().hex
    tmp = HOME / f"new-{key}"
    try:
        (tmp / "sung/part1").mkdir(parents=True)
        for a, b in ((vocals, "vocals.wav"), (backing, "backing.wav"), (original, "original.json"), (song, "song.json"),
                     (Path(checked) / "clean.wav", "clean.wav"), (Path(checked) / "report.json", "report.json")):
            try:
                os.link(a, tmp / b) if b.endswith(".wav") else shutil.copy2(a, tmp / b)
            except OSError:
                shutil.copy2(a, tmp / b)
        if (Path(checked) / "faults.json").exists():
            shutil.copy2(Path(checked) / "faults.json", tmp / "faults.json")
        for f in Path(sung).glob("part1/*"):
            if re.fullmatch(r"seg\d+\.wav|score\.json", f.name):
                link(f, tmp / "sung/part1" / f.name)
        write(tmp, dict(lines=list(lines), voice=None, voice_name=ORIGINAL, shift=0, mix=dict(MIX)))
        tmp.rename(HOME / key)
        return key
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def adopt(audio, words, gpu=None, listen=None, tell=lambda text: None):
    """Make a finished song editable from its sound file and words alone; returns (key, sentence for the user).

    The voice in the file is kept as it is; only lines changed later are sung again, in that same voice.
    """
    import contextlib
    import soundfile as sf
    gpu = gpu or contextlib.nullcontext
    resing.ready()
    base = resing.home(audio)
    log = base / "adopt.txt"
    tell("分开人声和伴奏")
    with gpu():
        vocals, backing = resing.stems(audio, base)
    jobs.checkpoint()
    words, song, why = resing.tidy(words), None, "这首歌没有歌词记录"
    if resing.phrases(words):
        tell("对齐歌词和人声")
        try:
            song = resing.timeline(vocals, words, base, log)
            if not resing.load(song)["passed"]:
                song = resing.arrange(audio, vocals, words, base, log, listen or gpu, tell)[0]
            why = "歌词和唱的对不上" if not resing.load(song)["passed"] else ""
        except ValueError as exc:
            why = str(exc)
        jobs.checkpoint()
    tmp = base / f"adopt-{uuid4().hex}"
    try:
        (tmp / "sung/part1").mkdir(parents=True)
        if why:
            song = tmp / "none.json"
            song.write_text(json.dumps(dict(passed=False, kept=[], lines=[])), encoding="utf-8")
        else:
            tell("切成可以单独重唱的小段")
            resing.call("render_score", song, vocals, tmp / "sung", "--part", 1, "--parts", 1, "--check", log=log)
            subprocess.run([FFMPEG, "-v", "error", "-i", str(vocals), "-ac", "1", "-ar", "24000", "-c:a", "pcm_f32le",
                            str(tmp / "all.wav")], check=True)
            sound = sf.read(tmp / "all.wav", dtype="float32")[0]
            for m in json.loads((tmp / "sung/part1/score.json").read_text(encoding="utf-8")):
                a, b = (round(t * 24) for t in m["time"])
                sf.write(tmp / f"sung/part1/seg{int(m['index']):03}.wav", sound[a:b], 24000, subtype="FLOAT")
        shutil.copy2(vocals, tmp / "clean.wav")
        (tmp / "report.json").write_text("{}", encoding="utf-8")
        key = keep(vocals, backing, song, song, tmp / "sung", tmp, [x["text"] for x in resing.load(song)["lines"]])
        write(folder(key), read(key) | dict(adopted=True))
        return key, f"{why}，所以不能逐句改歌词；人声和混音可以改。" if why else ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def size(text):
    """Characters of a Chinese line, syllables of an English one."""
    if HAN.search(text):
        if re.search(r"[A-Za-z]", text):
            raise ValueError("请整句用汉字，或整句用英文")
        return len(HAN.findall(text)), "个字"
    sys.path.append(str(resing.TOOLS))
    try:
        from english import read as syllables
    finally:
        sys.path.remove(str(resing.TOOLS))
    book = str(next(resing.ALIGNER.rglob("ds_cmudict*.txt")))
    return sum(len(r) for _, r in syllables(text, book)), "个音节"


def compare(key, text):
    """({line index: new words}, problems) of the edited words, one line each."""
    data, song = read(key), json.loads((folder(key) / "song.json").read_text(encoding="utf-8"))
    rows = [r.strip() for r in (text or "").splitlines() if r.strip()]
    if len(rows) != len(data["lines"]):
        return {}, [f"原来有 {len(data['lines'])} 句，现在有 {len(rows)} 句。请保持一句一行。"]
    changes, problems = {}, []
    for i, (old, new) in enumerate(zip(data["lines"], rows)):
        if old == new:
            continue
        need = len(song["lines"][i]["chars"])
        try:
            have, unit = size(new)
            if have != need:
                problems.append(f"第 {i + 1} 句「{new}」：需要 {need} {unit}，现在 {have} {unit}。")
        except ValueError as exc:
            problems.append(f"第 {i + 1} 句「{new}」：{exc}")
        changes[i] = new
    return changes, problems


def segments(key_home, lines):
    """Indexes of the sung segments that hold these lines."""
    song = json.loads((key_home / "song.json").read_text(encoding="utf-8"))
    score = json.loads((key_home / "sung/part1/score.json").read_text(encoding="utf-8"))
    out = []
    for m in score:
        a, b = m["core"]
        if any(min(b, song["lines"][i]["end"]) - max(a, song["lines"][i]["start"]) > .05 for i in lines):
            out.append(m["index"])
    return out


def faults(home, lines=None):
    """home: a version, or a folder with faults.json. What the check against the original singer found, all or on some lines."""
    try:
        found = json.loads((home / "faults.json").read_text(encoding="utf-8"))["faults"]
    except (OSError, ValueError, KeyError):
        return []
    if lines is None:
        return found
    song = json.loads((home / "song.json").read_text(encoding="utf-8"))["lines"]
    return [f for f in found if any(song[i]["start"] - .2 <= f["at"] <= song[i]["end"] + .1 for i in lines)]


def lrc(key):
    song = json.loads((folder(key) / "song.json").read_text(encoding="utf-8"))["lines"]
    return resing.lrc(dict(lines=[dict(start=x["start"], text=t) for x, t in zip(song, read(key)["lines"])]))


def octave(home, profile, log):
    """Octave shift that brings the song near the usual pitch of another voice, and how far apart they are."""
    out = home / "range.json"
    resing.call("voice_range", profile, out, log=log)
    own = json.loads(out.read_text(encoding="utf-8"))["midi"]
    song = json.loads((home / "song.json").read_text(encoding="utf-8"))
    notes = [(n["midi"], n["end"] - n["start"]) for x in song["lines"] for c in x["chars"] for n in c["notes"]]
    if not notes:
        return 0, 0.
    apart = sum(m * d for m, d in notes) / sum(d for _, d in notes) - own
    return (-12 if apart >= 9 else 12 if apart <= -9 else 0), apart


def sing(home, only, seed, log, gpu, tell):
    """Sing some segments again and check the whole song."""
    with gpu():
        resing.call("render_score", home / "song.json", home / "vocals.wav", home / "sung", "--part", 1, "--parts", 1,
                    "--voice", home / "original.json", "--only", json.dumps(only), "--seed", seed,
                    tell=lambda n: tell(f"重唱第 {n} 小段"), log=log, gpu=True)
    tell("混回整首，自动验收")
    new = home / "check"
    shutil.rmtree(new, ignore_errors=True)
    resing.call("check_song", home / "song.json", home / "vocals.wav", home / "backing.wav", home / "sung", new,
                resing.ALIGNER, log=log)
    resing.call("accept", home / "song.json", home / "vocals.wav", new, home / "sung", log=log)
    for name in ("clean.wav", "report.json", "faults.json"):
        (new / name).replace(home / name)
    shutil.rmtree(new)


def revoice(home, profile, shift):
    """lead.wav: the sung voice turned into another one."""
    import numpy as np
    import soundfile as sf
    from .voice_only import match_clock
    tmp = home / "voice"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        subprocess.run([FFMPEG, "-v", "error", "-i", str(profile), "-ac", "1", "-ar", "44100",
                        "-af", "silenceremove=start_periods=1:start_threshold=-45dB", "-t", "20", str(tmp / "target.wav")], check=True)
        subprocess.run([str(SEEDVC_DIR / ".venv/bin/python"), "inference.py", "--source", str(home / "clean.wav"),
                        "--target", str(tmp / "target.wav"), "--output", str(tmp / "out"), "--diffusion-steps",
                        str(CFG.get("voice", {}).get("diffusion_steps", 20)), "--f0-condition", "True",
                        "--auto-f0-adjust", "False", "--semi-tone-shift", str(shift), "--fp16", "True"], cwd=SEEDVC_DIR,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=freest_gpu(),
                                PATH=os.path.expanduser("~/.local/bin:") + os.environ["PATH"]), check=True)
        jobs.checkpoint()
        old, sr = sf.read(home / "clean.wav", dtype="float32", always_2d=True)
        new, rate = sf.read(next((tmp / "out").glob("*.wav")), dtype="float32", always_2d=True)
        if sr != rate:
            raise ValueError("换声后采样率不一致。")
        lead, _ = match_clock(old.mean(1), new.mean(1), sr)
        sf.write(tmp / "lead.wav", np.repeat(lead[:, None], 2, 1), sr, subtype="FLOAT")
        (tmp / "lead.wav").replace(home / "lead.wav")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def mix(home, settings):
    out, s = home / "mix.mp3", MIX | settings
    tmp = home / f"{uuid4().hex}.mp3"
    lead = home / ("lead.wav" if (home / "lead.wav").exists() else "clean.wav")
    fx = (f",rubberband=tempo={s['tempo'] / 100:.4f}:pitch={2 ** (s['pitch'] / 12):.6f}:pitchq=quality"
          if s["tempo"] != 100 or s["pitch"] else "")
    r = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(home / "backing.wav"), "-i", str(lead), "-filter_complex",
                        f"[0:a]volume={s['backing'] / 100:.3f},aformat=channel_layouts=stereo[b];"
                        f"[1:a]volume={s['voice'] / 100:.3f},aformat=channel_layouts=stereo[v];"
                        f"[b][v]amix=inputs=2:duration=first:normalize=0{fx},alimiter=limit=0.95:level=false:latency=true",
                        "-b:a", "256k", str(tmp)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("混音失败：" + r.stderr[-300:])
    tmp.replace(out)
    return out


def change(key, text, again=(), voice=None, voice_name=ORIGINAL, profile=None, shift="自动", settings=None,
           gpu=None, tell=lambda text: None):
    """A new version; returns (key, sentences on what was done). The version it comes from is not touched.

    again: numbers of lines (from 0) to sing once more; voice: key of the voice, None for the singer's own.
    """
    import contextlib
    gpu = gpu or contextlib.nullcontext
    changes, problems = compare(key, text)
    if problems:
        raise ValueError(" ".join(problems[:6]))
    old, source = read(key), folder(key)
    lines = sorted({*changes, *again})
    settings = MIX | old["mix"] | (settings or {})
    if not any((lines, voice != old["voice"], settings != MIX | old["mix"],
                voice and OCTAVES.get(shift) not in (None, old["shift"]))):
        raise ValueError("还没有改动任何内容。")
    new = uuid4().hex
    tmp, notes = HOME / f"new-{new}", []
    HOME.mkdir(parents=True, exist_ok=True)
    log = tmp / "log.txt"
    try:
        shutil.copytree(source, tmp, copy_function=link, ignore=shutil.ignore_patterns("mix.mp3", "log.txt", "*.tmp"))
        data = old | dict(parent=key, mix=settings)
        if lines:
            resing.ready()
            if changes:
                tell("核对新歌词的读音")
                (tmp / "changes.json").write_text(json.dumps(changes, ensure_ascii=False), encoding="utf-8")
                resing.call("edit_lines", tmp / "original.json", tmp / "song.json", tmp / "changes.json", resing.ALIGNER,
                            tmp / "edited.json", log=log)
                (tmp / "edited.json").replace(tmp / "song.json")
                data["lines"] = [changes.get(i, x) for i, x in enumerate(old["lines"])]
            only, seed = segments(tmp, lines), int(time.time()) % 100000
            best = None
            for n in range(2):  # one more try when the check finds something on these lines
                sing(tmp, only, seed + n, log, gpu, tell)
                bad = len(faults(tmp, lines))
                if best is None or bad < best[0]:
                    shutil.rmtree(tmp / "best", ignore_errors=True)
                    (tmp / "best").mkdir()
                    for name in ("clean.wav", "report.json", "faults.json"):
                        shutil.copy2(tmp / name, tmp / "best" / name)
                    shutil.copytree(tmp / "sung", tmp / "best/sung", copy_function=link)
                    best = bad, n
                if not bad:
                    break
            for name in ("clean.wav", "report.json", "faults.json"):
                (tmp / "best" / name).replace(tmp / name)
            shutil.rmtree(tmp / "sung")
            (tmp / "best/sung").rename(tmp / "sung")
            shutil.rmtree(tmp / "best")
            notes.append(f"重唱了第 {'、'.join(str(i + 1) for i in lines)} 句" +
                         ("，自动验收没有发现问题。" if not best[0] else "，请重点听：" + describe(faults(tmp, lines))))
        if voice is None:
            (tmp / "lead.wav").unlink(missing_ok=True)
            data.update(voice=None, voice_name=ORIGINAL, shift=0)
        elif lines or voice != old["voice"] or OCTAVES.get(shift) not in (None, old["shift"]):
            by, apart = octave(tmp, profile, log)
            by = by if OCTAVES.get(shift) is None else OCTAVES[shift]
            tell(f"换成「{voice_name}」的声音")
            with gpu():
                revoice(tmp, profile, by)
            data.update(voice=voice, voice_name=voice_name, shift=by)
            left = apart + by
            notes.append(f"已换成「{voice_name}」" + (f"，人声移了 {by:+d} 半音" if by else "") + "。" +
                         (f"这首歌比这个声音平时{'高' if left > 0 else '低'}约 {abs(left):.0f} 个半音，可能不太自然。" if abs(left) >= 7 else ""))
        tell("混音")
        mix(tmp, settings)
        write(tmp, data)
        jobs.checkpoint()
        tmp.rename(HOME / new)
        return new, notes or ["已按新的设置混音。"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def describe(found, most=6):
    if not found:
        return "没有发现问题。"
    rows = [f"{resing.clock(f['at'])} {f['kind']}" for f in found[:most]]
    return "；".join(rows) + (f"；另有 {len(found) - most} 处" if len(found) > most else "") + "。"
