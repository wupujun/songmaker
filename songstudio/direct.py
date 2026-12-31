"""A new song sung by a chosen voice from its score: the composer writes and sings a guide, the voice sings the
guide's melody, and the guide's own voice is replaced. No torch here."""
import json
import re
import shutil
import statistics
from pathlib import Path
from uuid import uuid4

from . import jobs, resing, voice
from .config import OUT_DIR

TAKES = 3        # guides for a preview until every line is sung
FULL_TAKES = 2   # a whole song takes a minute each
LEAST = .5       # below this share of the words a guide is not worth singing
LINES = 4        # a preview of 30 seconds holds four lines
LATIN = re.compile(r"[A-Za-z]")


def usable(lyrics):
    """Whether the words can be sung from a score here: Chinese only."""
    words = re.sub(r"\[[^\]\n]*\]", "", lyrics or "")
    return bool(re.search(r"[一-鿿]", words)) and not LATIN.search(words)


def short(lyrics, most=LINES):
    """The first lines of an excerpt, with its section tag."""
    out, n = [], 0
    for row in (r for r in lyrics.splitlines() if r.strip()):
        if not row.strip().startswith("["):
            n += 1
            if n > most:
                break
        out.append(row)
    return "\n".join(out)


def prompt(key, sample, log, cleaned=False):
    """Folder with the phrase of a voice and its score; made once for each voice."""
    folder = voice.VOICE_DIR / "prompts" / re.sub(r"\W", "-", key)
    if not (folder / "clean/prompt.json").exists():
        tmp = folder.with_name(uuid4().hex)
        try:
            resing.call("voice_prompt", resing.ALIGNER, Path(sample).resolve(), tmp.resolve(), log=log)
            shutil.rmtree(folder, ignore_errors=True)
            tmp.rename(folder)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return folder / "clean" if cleaned else folder


def heard(song, lyrics):
    """(share of the words that are really sung, texts of the lines that are not)."""
    rows = [r for r in resing.tidy(lyrics).splitlines() if resing.phrases(r)]
    count = lambda text: len(re.findall(r"[一-鿿]", text))
    lost = [rows[i] for i in song.get("dropped", []) if i < len(rows)]
    if not song["passed"]:
        bad = {p["line"] for p in song["problems"] if isinstance(p.get("line"), int)}
        lost += [x["text"] for i, x in enumerate(song["lines"]) if i in bad or not bad]
    return 1 - min(1, sum(map(count, lost)) / max(1, sum(map(count, rows)))), lost


def octave(song, middle):
    """Octave shift that brings the melody nearest to the usual pitch of the voice."""
    notes = [n["midi"] for x in song["lines"] for c in x["chars"] for n in c["notes"] for _ in range(max(1, round((n["end"] - n["start"]) * 20)))]
    if not notes or not middle:
        return 0
    apart = statistics.median(notes) - middle
    return min((0, 12, -12), key=lambda s: (abs(apart + s), abs(s)))


def guide(make, lyrics, work, gpu, takes, tell):
    """The best guide of a few tries: (result of the composer, folder, timeline, share, lost lines, number of tries)."""
    best = None
    for n in range(1, takes + 1):
        tell(f"第 {n} 次作曲" if n > 1 else "正在作曲")
        made, folder = make(n), work / f"take{n}"
        folder.mkdir(parents=True)
        jobs.checkpoint()
        tell("检查歌词有没有唱全")
        with gpu():
            vocals, _ = resing.stems(Path(made["path"]).resolve(), folder)
        line = resing.timeline(vocals, resing.tidy(lyrics), folder, work / "log.txt", "guide_timeline")
        share, lost = heard(resing.load(line), lyrics)
        print(f"照谱唱：第 {n} 次作曲，唱清 {share:.0%}", flush=True)
        if best is None or share > best[3]:
            best = made, folder, line, share, lost, n
        if share >= 1:
            break
    return best[:5] + (n,)


def sing(make, lyrics, key, sample, middle, gpu, takes=TAKES, cleaned=False, tell=lambda text: None):
    """make(n) composes a guide and returns {path, seed}. Returns {mix, made, note}; ValueError tells why it failed."""
    resing.ready()
    work = (OUT_DIR / f"direct-{uuid4().hex}").resolve()
    work.mkdir(parents=True)
    log = work / "log.txt"
    try:
        tell("准备所选声音的参考句")
        phrase = prompt(key, sample, log, cleaned).resolve()
        made, folder, line, share, lost, tries = guide(make, lyrics, work, gpu, takes, tell)
        song = resing.load(line)
        lines = [x for x in song["lines"] if song["passed"] or x["text"] not in lost]
        if share < LEAST or not lines:
            raise ValueError(f"作曲 {tries} 次，每次都漏唱了一大半歌词，已停止。请再试一次，或把歌词改短、改得更好唱。")
        shift = octave(song, middle)
        for c in (c for x in lines for c in x["chars"]):
            for note in c["notes"]:
                note["midi"] += shift
        # what the guide sings outside the words is another singer, so it is left out
        target = work / "target.json"
        target.write_text(json.dumps(dict(song, lines=lines, kept=[], problems=[], passed=True), ensure_ascii=False), encoding="utf-8")
        vocals, backing = resing.stems(None, folder)
        with gpu():
            resing.call("render_score", target, vocals, work / "sung", "--part", 1, "--parts", 1, "--prompt", phrase,
                        log=log, gpu=True, tell=lambda n: tell(f"用所选声音照谱唱 {n}"))
        tell("混音并检查")
        resing.call("check_song", target, vocals, backing, work / "sung", work / "song", resing.ALIGNER, log=log)
        out = OUT_DIR / f"{uuid4().hex}.mp3"
        shutil.move(work / "song/mix.mp3", out)
        note = f"作曲 {tries} 次" if tries > 1 else ""
        if lost:
            note += f"{'，仍' if note else ''}有 {len(lost)} 句没唱清，已略过"
        return dict(mix=out, made=made, note=note, lost=lost)
    finally:
        shutil.rmtree(work, ignore_errors=True)
