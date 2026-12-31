"""One interface for singing a song again, whatever model sings.

    extract(song[, words])             -> features.json   what was sung, and how
    sing(features, words, voice, ...)  -> vocal.wav + take.json   the voice alone, and what was used to make it

The pages have their own ways to the same tools. This one is for comparing ways to sing: the same input goes to every
engine, and take.json says which features the engine used and which were lost. Judging a take is left to scripts/eval.
A new model is one function in ENGINES. No torch here.

    python -m songstudio.resinger extract <song> [words.txt] [folder] [--vocals f --backing f] [--timeline f]
    python -m songstudio.resinger sing <features.json> <folder> [--words f | --target f] [--voice id or folder] [--follow score]
    python -m songstudio.resinger batch <jobs.json> <folder>   many takes without anyone watching

jobs.json is a list of {name, song, lyrics, and any of vocals, backing, timeline, words, target, voice, shift, follow, engine,
seed}; lyrics and words are files. A song is measured once, however many takes it has. A take that fails does not stop
the others, and a batch that broke off goes on where it stopped. summary.json has the seconds of every step.
"""
import argparse
import contextlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import direct, jobs, resing, voice as voices
from .config import DATA_DIR
from .gpu import query

GUIDANCE = .5    # for the original voice
CLEAR = .85      # share of the characters of a line that must be heard, or the line is sung again
# How unclear passages are sung again, in turn: (added to the seed, one take each; guidance: None as before, 0 the model's own, for lines heard less than this)
AGAIN = ((1000, 2000, 4000, 5000), None, CLEAR), ((3000,), 1., .75), ((0,), 0, .6)
EARS = (.3, .25), (.1, .1)  # seconds before and after a line that are listened to
LAYERED = .04, .07  # share of the voice off the singer's pitch: maybe, surely several voices on top of each other
LOST = .6         # a line heard less than this is as good as lost
VERSION = 4      # of the two files; raise it when extract or breaths changes, so that songs are measured again
RATE = 50        # curve points in a second, as in score_style.py
MOVED = .011     # seconds a character may differ from the original and still count as not moved
QUIET = 52       # dB under the loudest singing below which a pause holds no breath
SOFT = re.compile("[zcs]h|[ptkbdgfhjqxzcs]")  # initials without pitch
# Everything a performance is made of. `extract` measures all but the last two.
FEATURES = dict(words="字和读音", times="每个字的起止", notes="简谱", curve="音高起伏（滑音、颤音）", line_loudness="每句的轻重",
                loudness="每个字的轻重", breaths="换气的位置", timbre="音色样本", breathiness="气声", attack="咬字的力度")
UNMEASURED = "breathiness", "attack"


def card():
    """The same card for every take. The same seed sounds different on another model of card, so takes from two cards
    could not be compared; the pages take whichever card has more room."""
    cards = query()
    return str(max(cards, key=lambda g: (g["cc"], -g["index"]))["index"]) if cards else "0"


def frame(t):
    return int(round(t * RATE))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return Path(path)


def claim(song, curve):
    """Keep the original voice wherever someone sings and no line does, so that no passage falls silent unnoticed."""
    sys.path.append(str(resing.TOOLS))
    import align_core
    top = sorted(curve["db"])[round(.95 * (len(curve["db"]) - 1))] - 31
    voiced = [f > 0 and d > top for f, d in zip(curve["f0"], curve["db"])]
    first, more = [0], []
    for x in song["lines"]:
        first.append(first[-1] + len(x["chars"]))
    for a, b in align_core.unclaimed(voiced, RATE, [(x["start"], x["end"]) for x in song["lines"] + song["kept"]]):
        more.append(dict(before=first[sum(x["start"] < a for x in song["lines"])], start=a, end=b, why="歌词不符"))
    return dict(song, kept=sorted(song["kept"] + more, key=lambda k: k["start"]))


def breaths(lines, f0, db):
    """[(start, end)] of sound without pitch between two lines: where the singer breathes."""
    top, out = max(db, default=0), []
    spans = [(x["chars"][0]["start"], x["chars"][-1]["end"]) for x in lines if x["chars"]]
    for i, (start, _) in enumerate(spans):
        a = max(start - 1, spans[i - 1][1] + .05 if i else 0)
        run = None
        for k in range(frame(a), min(frame(start), len(db)) + 1):
            on = k < min(frame(start), len(db)) and f0[k] <= 0 and db[k] > top - QUIET
            if on and run is None:
                run = k
            elif not on and run is not None:
                if k - run >= .08 * RATE:
                    out.append((run / RATE, k / RATE))
                run = None
    return out


@contextlib.contextmanager
def timed(seconds, step):
    began = time.time()
    try:
        yield
    finally:
        seconds[step] = round(seconds.get(step, 0) + time.time() - began, 1)


def halved(words, long):
    """The words with every line of `long` (phrases joined by a space) cut in two at the pause nearest its middle."""
    out = []
    for row in words.split("\n"):
        parts = resing.phrases(row)
        if len(parts) < 2 or " ".join(parts) not in long:
            out.append(row)
            continue
        size = [len("".join(parts[:k])) for k in range(len(parts) + 1)]
        cut = min(range(1, len(parts)), key=lambda k: abs(size[k] - size[-1] / 2))
        out += [" ".join(parts[:cut]), " ".join(parts[cut:])]
    return "\n".join(out)


def unhurried(file, words, vocals, folder, log):
    """Lines too long for the note reader stay in the original voice. Cut them at a pause and align again."""
    for _ in range(2):
        song = load(file)
        parted = halved(words, {k.get("text") for k in song["kept"] if k.get("why") == "太长"})
        if parted == words:
            break
        trial = resing.timeline(vocals, parted, folder, log)
        if resing.loss(load(trial)) >= resing.loss(song):
            break
        file, words = trial, parted
    return file


def unfit(source, given, folder, log):
    """Why the given words are not those of this recording, or "": what is sung decides, not what was given."""
    try:
        if not (found := resing.heard(source, contextlib.nullcontext)):
            return ""
        fit = resing.match(given, found, folder, log)["fit"]
        size = lambda text: len("".join(text.split()))
        short = size(given) < .6 * size(" ".join(r for x in load(found) for r in x["rows"]))
    except ValueError:  # nothing to compare with
        return ""
    if fit >= .2 and (fit >= resing.PUBLISHED or not short):  # hard to hear is no proof that the words are wrong
        return ""
    return f"给的歌词{'只有录音里的一部分' if fit >= .2 else '不是这段录音唱的'}（吻合 {fit:.0%}），以录音为准，没有用。"


def words_of(source, vocals, given, folder, log):
    """(timeline file, where the words come from, what was changed, {line: remark}).

    Given words say which characters; how often, in which order and when they are sung comes from the recording.
    Without them, or when they are of another song: published ones that fit what is heard, else what is heard. The search sends only title and artist.
    """
    origin, found = "给的歌词", None
    why = [w] if given and (w := unfit(source, given, folder, log)) else []
    if not given or why:
        found = resing.published(source, source.name)
        if not found:
            given = resing.recognise(source)
            if not given.strip():
                raise ValueError("没有给歌词，也没有听出歌词。请给歌词。")
            file, sung, notes = resing.mend(vocals, given, folder, log, contextlib.nullcontext)
            return unhurried(file, sung, vocals, folder, log), "听写", why, notes
        given, origin = found
    file, sung, notes, changes = resing.arrange(source, vocals, given, folder, log, contextlib.nullcontext)
    return unhurried(file, sung, vocals, folder, log), origin, why + changes, notes


def extract(source, words=None, out=None, vocals=None, backing=None, timeline=None):
    """Measure how a song was sung. Give vocals and backing when they are already apart, timeline when it is checked.

    words: None listens for them. They are fitted to the recording, unless a timeline is given.
    Without a folder the result goes to the cache of the song. The same song and words are never measured twice.
    """
    source = Path(source).resolve()
    tools = [(resing.TOOLS / f"{n}.py").read_bytes() for n in ("align_core", "auto_timeline", "hfa_align", "line_score", "voice_curve", "score_style", "lyric_match", "transcribe")]
    parts = [Path(x).resolve().read_bytes() if x else "" for x in (vocals, backing, timeline)]
    mark = resing.digest(VERSION, resing.home(source).name, resing.tidy(words) if words else "", *tools, *parts)
    out = Path(out).resolve() if out else resing.home(source) / f"features-{mark}"
    if (out / "features.json").exists() and load(out / "features.json").get("mark") == mark:
        return out / "features.json"
    resing.ready()
    out.mkdir(parents=True, exist_ok=True)
    log, seconds = out / "log.txt", {}
    if not (vocals and backing):
        with timed(seconds, "分离人声和伴奏"):
            vocals, backing = resing.stems(source, resing.home(source))
    vocals, backing = Path(vocals).resolve(), Path(backing).resolve()
    origin, changes, notes = "给的时间线", [], {}
    with timed(seconds, "听写、核对歌词，对齐音符"):
        if not timeline:
            timeline, origin, changes, notes = words_of(source, vocals, resing.tidy(words or ""), out, log)
        song = load(timeline)
    if not song["passed"]:
        raise resing.Rejected(resing.failure_text(song), song)
    with timed(seconds, "量音高和轻重"):
        resing.call("voice_curve", vocals, out / "curve.json", log=log, gpu=True)
    curve = load(out / "curve.json")
    song = claim(song, curve)
    return save(out / "features.json", dict(
        version=VERSION, mark=mark, source=str(source), vocals=str(vocals), backing=str(backing), song=song, curve=curve,
        lyrics=dict(origin=origin, changes=changes, doubts=notes),
        breaths=breaths(song["lines"], curve["f0"], curve["db"]), missing=[FEATURES[k] for k in UNMEASURED], seconds=seconds))


def layers(features):
    """A sentence for the user when several voices are sung on top of each other in the original, else ""."""
    features = Path(features).resolve()
    curve = features.with_name("curve.json")
    f = load(features)
    if not curve.exists():
        save(curve, f["curve"])
    return layered(f["vocals"], curve, features.with_name("layers.json"), features.with_name("log.txt"))


def layers_of(source):
    """The same for a song that has not been measured yet; takes about half a minute the first time."""
    home = resing.home(Path(source).resolve())
    vocals, _ = resing.stems(source, home)
    curve, log = home / "curve.json", home / "layers.txt"
    if not curve.exists():
        resing.call("voice_curve", vocals, curve, log=log, gpu=True)
    return layered(vocals, curve, home / "layers.json", log)


def layered(vocals, curve, out, log):
    if not out.exists():
        resing.call("layers", vocals, curve, out, log=log)
    return warning(load(out)["layered"])


def warning(share):
    if share < LAYERED[0]:
        return ""
    return "这首歌里有几层人声叠在一起，量不准原唱，旧词也会留在伴奏里。请换一个只有一个人唱、没有和声的版本。" if share >= LAYERED[1] else \
        "这首歌里可能有和声或第二个人的声音，重唱的效果会打折扣。有一个人唱的版本就换一个。"


def program():
    """What sang: the commit, and a digest of the files that decide the sound, which also shows changes not committed."""
    try:
        commit = subprocess.run(["git", "-C", str(resing.TOOLS), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        commit = ""
    files = [Path(__file__), *(resing.TOOLS / f"{n}.py" for n in ("relyric", "render_score", "check_song", "finish", "transcribe", "voice_quality"))]
    return dict(commit=commit, files=resing.digest(*(f.read_bytes() for f in files)))


def curve_for(song, target, f0, shift=0):
    """(pitch in Hz 50 times a second for the new words, None where only the notes are known; lines without a curve).

    The pitch of the original goes on wherever a character keeps its place. A new character sounds from its vowel on and
    has no pitch in an initial that has none. A line with other times or another number of characters follows its notes.
    """
    out, known, plain = [None] * len(f0), [], []
    old = {round(x["chars"][0]["start"], 2): x for x in song["lines"] if x["chars"]}
    for n, line in enumerate(x for x in target["lines"] if x["chars"]):
        chars = line["chars"]
        times = [c.get("at") or [c["start"], c["end"]] for c in chars]
        was = old.get(round(times[0][0], 2), dict(chars=[]))["chars"]
        a, b = frame(chars[0]["start"]), min(frame(chars[-1]["end"]) + 1, len(f0))
        same = len(was) == len(chars) and all(abs(t - o[k]) < MOVED for c, o in zip(times, was) for t, k in zip(c, ("start", "end"))) \
            and all([x["midi"] - shift for x in c["notes"]] == [x["midi"] for x in o["notes"]] for c, o in zip(chars, was))
        known.append((a, b, same))
        if not same:
            plain.append(n)
            continue
        out[a:b] = [0.] * (b - a)
        for i, (c, o) in enumerate(zip(chars, was)):
            lo, end = frame(c["start"]), min(frame(c["end"]), b)
            hi = max(end, frame(chars[i + 1]["start"]) if i + 1 < len(chars) else end)
            row = [float(x) for x in f0[lo:hi]]
            if c["text"] != o["text"]:
                on = [k for k, x in enumerate(row) if x > 0]
                if on:  # the old consonant leaves no hole in the new syllable
                    for k in range(min(end - lo, len(row))):
                        if row[k] <= 0:
                            left, right = [x for x in on if x < k][-1:], [x for x in on if x > k][:1]
                            p, q = (left or right)[0], (right or left)[0]
                            row[k] = row[p] + (row[q] - row[p]) * ((k - p) / (q - p) if q > p else 0)
                else:
                    row = [c["notes"][0]["midi"] * 100. - shift * 100] * len(row)
                if SOFT.match(c["pinyin"]):
                    vowel = c.get("beat", o.get("vowel", c["start"]))
                    quiet = max(1, frame(vowel - c["start"]) - 1)
                    row[:quiet] = [0.] * len(row[:quiet])
            out[lo:lo + len(row)] = [440 * 2 ** ((x + shift * 100 - 6900) / 1200) if x > 0 else 0. for x in row]
    # A pause between two known lines has no pitch. Left unknown, the whole passage would fall back to its notes.
    edges = [(0, 0, True)] + known + [(len(f0), len(f0), True)]
    for (_, end, one), (start, _, two) in zip(edges, edges[1:]):
        if one and two:
            out[end:start] = [0.] * max(0, start - end)
    return out, plain


def sample(voice, log):
    """Folder with the voice sample: an id of the voice list, or a folder. None: the singer of the song."""
    if not voice:
        return None
    if (Path(voice) / "prompt.json").exists():
        return Path(voice).resolve()
    chosen = DATA_DIR / "scores/voices" / voice  # picked from a whole song, better than one from the short recording
    if re.fullmatch(r"\w+", str(voice)) and (chosen / "prompt.json").exists():
        return chosen
    if voice not in voices.catalog()["items"]:
        raise ValueError(f"声音列表里没有这个人声：{voice}")
    return direct.prompt(voice, voices.paths(voice)[1], log).resolve()


@dataclass
class Job:
    """What an engine gets. Paths are absolute; times are those of the song."""
    vocals: Path
    backing: Path
    original: Path          # checked timeline of the words that were sung
    target: Path            # the same for the words to sing
    curve: Path | None      # pitch in Hz, 50 a second
    voice: Path | None      # folder with prompt.wav and prompt.json
    seed: int
    out: Path
    log: Path
    tell: Callable | None = None
    listen: bool = False    # check by ear model that new words are clear
    guidance: float | None = None  # None: what the model came with
    finish: bool = True
    card: str = "0"         # index of the graphics card
    cache: Path | None = None  # folder of the features: what does not depend on the take can stay here
    seconds: dict = field(default_factory=dict)  # step: how long it took
    notes: dict = field(default_factory=dict)    # anything else the engine wants to have in take.json


def heard_right(job, sounds, lines):
    """For every sound file: {line: share of its characters that are heard} for the numbers in `lines`."""
    import numpy as np
    import soundfile as sf
    spec = importlib.util.spec_from_file_location("eval_words", resing.TOOLS.parent / "eval/words.py")
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    rows = [x for x in load(job.target)["lines"] if x["chars"]]
    parts, windows, at = [], [], 0.
    for f in sounds:  # one after the other in one file: the ear model is loaded once
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        for before, after in EARS:  # a line on the edge is heard right in one window and wrong in the next
            windows += [[round(at + max(0, rows[n]["chars"][0]["start"] - before), 2), round(at + min(len(x) / sr, rows[n]["chars"][-1]["end"] + after), 2)] for n in lines]
        parts += [x.mean(1), np.zeros(sr, np.float32)]
        at += len(x) / sr + 1
    file = job.out / "listen.wav"
    sf.write(file, np.concatenate(parts), sr)
    said = resing.hear(file, job.out, job.log, windows)
    file.unlink()
    out = []
    for k in range(len(sounds)):
        got = {n: 0. for n in lines}
        for e in range(len(EARS)):
            first = (k * len(EARS) + e) * len(lines)
            for n, x in zip(lines, said[first:first + len(lines)]):
                ok = judge.right(rows[n]["text"], " ".join(x["rows"]))
                got[n] += sum(ok) / max(1, len(ok)) / len(EARS)
        out.append(got)
    return out


def together(folder, only, out):
    """The passages `only` of a folder with sung passages at their place in the song, for listening."""
    import numpy as np
    import soundfile as sf
    parts, y = [], None
    for m in load(folder / "part1/score.json"):
        if m["index"] in only:
            x, sr = sf.read(folder / f"part1/seg{int(m['index']):03}.wav", dtype="float32")
            parts.append((m["time"][0] / 1000, m["core"], x))
    y = np.zeros(round((max(core[1] for _, core, _ in parts) + 1) * sr), np.float32)
    for at, core, x in parts:
        a, b = max(0, round((core[0] - .1 - at) * sr)), min(len(x), round((core[1] + .1 - at) * sr))
        to = round(at * sr) + a
        y[to:to + b - a] = x[a:b][:len(y) - to]
    sf.write(out, y, sr)
    return out


def clearer(job, sing, joined):
    """Sing the passages with unclear lines again and keep each one that is heard better.

    Another seed usually makes a line clear. Pressing the words harder does too but sounds less like a person, so it comes
    later, and the model's own strength only helps lines that hardly anyone would understand.
    """
    rows = [x for x in load(job.target)["lines"] if x["chars"]]
    with timed(job.seconds, "听写新唱的词"):
        heard, = heard_right(job, [joined / "clean.wav"], list(range(len(rows))))
    inside = {}
    for m in load(job.out / "sung/part1/score.json"):
        lo, hi = m["core"]
        inside[m["index"]] = [n for n, x in enumerate(rows) if x["chars"][0]["start"] < hi - .05 and x["chars"][-1]["end"] > lo + .05]
    tried, better = 0, {}

    def worth(ears, v):  # one line nobody understands is worse than several that are a little unclear
        return sum(ears[n] - (ears[n] < LOST) for n in v)

    for k, (seeds, guidance, least) in enumerate(AGAIN):
        parts = {i: v for i, v in inside.items() if any(heard[n] < least for n in v)}
        if not parts:
            continue
        tried += len(parts)
        folders = [job.out / f"sung-again{k + 1}{chr(97 + t)}" for t in range(len(seeds))]
        for folder in folders:
            shutil.copytree(job.out / "sung", folder)
        sing(folders[0], job.guidance if guidance is None else guidance or None, list(parts), job.seed + seeds[0], [[str(d), job.seed + x] for d, x in zip(folders[1:], seeds[1:])])
        with timed(job.seconds, "听写新唱的词"):
            takes = heard_right(job, [together(d, list(parts), d / "all.wav") for d in folders], sorted({n for v in parts.values() for n in v}))
        for folder, now in zip(folders, takes):
            for i, v in parts.items():
                if worth(now, v) > worth(heard, v):
                    better[i] = "模型自带" if guidance == 0 else guidance or job.guidance
                    heard.update({n: now[n] for n in v})
                    shutil.copy(folder / f"part1/seg{int(i):03}.wav", job.out / "sung/part1")
    if better:
        joined = join(job, "sung", "joined-mixed")
    job.notes["clear"] = dict(sung_again=tried, better=len(better), guidance=list(better.values()), unclear=[rows[n]["text"] for n, x in heard.items() if x < CLEAR])
    return joined


def join(job, sung, out):
    with timed(job.seconds, "拼接和自查"):
        resing.call("check_song", job.target, job.vocals, job.backing, job.out / sung, job.out / out, resing.ALIGNER, log=job.log)
    return job.out / out


def soulx(job):
    """SoulX-Singer sings each passage; check_song joins them on the time of the song and evens the lines out."""
    own = job.cache / "soulx-voice" if job.cache and not job.voice else None  # the singer's sample is chosen once
    voice = job.voice or (own if own and (own / "prompt.json").exists() else None)

    def sing(folder, guidance, only=None, seed=None, also=()):
        prompt = voice or (job.out / "sung/part1" if only is not None else None)
        resing.call("render_score", job.target, job.vocals, folder, "--part", 1, "--parts", 1, "--seed", job.seed if seed is None else seed,
                    *(["--prompt", prompt] if prompt else ["--voice", job.original]),
                    *(["--curve", job.curve] if job.curve else []), *(["--guidance", guidance] if guidance is not None else []),
                    *(["--only", json.dumps(only)] if only is not None else []), *(["--also", json.dumps(also)] if also else []), log=job.log, gpu=job.card, tell=job.tell)
    with timed(job.seconds, "重唱"):
        sing(job.out / "sung", job.guidance)
    if own and not voice:
        own.mkdir(exist_ok=True)
        for name in ("prompt.wav", "prompt.json"):  # the json last: it says the sample is complete
            shutil.copy(job.out / "sung/part1" / name, own / name)
    joined = join(job, "sung", "joined")
    if job.curve:
        rows = job.log.read_text(encoding="utf-8")
        job.notes.update(passages_with_curve=rows.count("照原唱的起伏"), passages_from_notes=rows.count("照谱唱"))
    if job.listen:
        joined = clearer(job, sing, joined)
    job.notes["report"] = load(joined / "report.json")
    if not job.finish:
        return joined / "clean.wav"
    with timed(job.seconds, "逐字轻重和高音"):
        resing.call("finish", job.original, job.target, job.vocals, joined / "clean.wav", job.out / "finished.wav", log=job.log)
    return job.out / "finished.wav"


@dataclass
class Engine:
    run: Callable     # Job -> sound file of the voice alone, as long as the song
    uses: frozenset   # keys of FEATURES it can follow
    name: str


ENGINES = dict(soulx=Engine(soulx, frozenset(("words", "times", "notes", "curve", "line_loudness", "timbre")), "SoulX-Singer"))


def sing(features, out, words=None, target=None, voice=None, shift=0, follow="curve", engine="soulx", seed=1267, guidance=None, finish=None, listen=None, tell=None, read=(), trial=False):
    """Sing a song again. Returns the path of take.json; the voice alone is vocal.wav beside it.

    words: new words with the characters and pauses of the old ones; None keeps the words. target: a timeline of its own
    instead, for other times, notes or numbers of characters. voice: None is the singer of the song. shift: semitones.
    guidance, finish: how hard the words are pressed on the singing, and whether loudness and treble follow the original;
    listen: hear new words and sing unclear passages again; None does so for new words in the original voice.
    trial: allow a take with a step left out or a recording with several voices, for comparisons only. It says so in
    `left_out` of take.json, and the library does not take it.
    None takes what passed the tests: GUIDANCE and yes for the original voice, the model's own value and no otherwise.
    follow: "curve" takes the slides and vibrato of the original along, "score" only the notes.
    """
    if engine not in ENGINES:
        raise ValueError(f"没有这个重唱模型：{engine}。可以用：{'、'.join(ENGINES)}")
    if follow not in ("curve", "score"):
        raise ValueError("follow 只能是 curve 或 score。")
    if words and target:
        raise ValueError("新词和自备的时间线只能给一个。")
    out, given, began = Path(out).resolve(), load(features), time.time()
    left_out = []
    if words and not voice and not shift:
        layers(features)
        if (share := load(Path(features).resolve().with_name("layers.json"))["layered"]) >= LAYERED[1]:
            left_out.append(warning(share))
        if listen is False:
            left_out.append("没有做“没唱清就重唱”。")
        if finish is False:
            left_out.append("没有做逐字轻重和补高音。")
        if left_out and not trial:
            raise ValueError("不能这样唱：" + "".join(left_out))
    if (out / "take.json").exists():
        raise ValueError(f"这个文件夹里已经有一次重唱：{out}")
    resing.ready()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log, song = out / "log.txt", given["song"]
    original, seconds = save(out / "original.json", song), {}
    if words:
        (out / "words.txt").write_text(resing.tidy(words), encoding="utf-8")
        with timed(seconds, "套上新词"):
            resing.call("relyric", original, out / "words.txt", out / "relyric.json", "--room", *(x for fix in read for x in ("--read", fix.replace("著", "着"))), log=log)
    new = load(target or (out / "relyric.json" if words else original))
    plain_case, fresh = not voice and not shift, [x["text"] for x in new["lines"]] != [x["text"] for x in song["lines"]]
    if guidance is None and plain_case:
        guidance = GUIDANCE
    if finish is None:
        finish = plain_case
    if shift:
        for x in (x for line in new["lines"] for c in line["chars"] for x in c["notes"]):
            x["midi"] += shift
    if voice:  # what is sung outside the words is the voice of the original singer
        new["kept"] = []
    own = save(out / "target.json", new)
    curve, plain = None, []
    if follow == "curve":
        row, plain = curve_for(song, new, given["curve"]["f0"], shift)
        curve = save(out / "curve.json", row)
    with timed(seconds, "准备音色样本"):
        voice_sample = sample(voice, log)
    job = Job(Path(given["vocals"]), Path(given["backing"]), original, own, curve, voice_sample, seed, out, log, tell, plain_case and fresh if listen is None else listen, guidance, finish, card(), Path(features).resolve().parent, seconds)
    made, how = ENGINES[engine].run(job), ENGINES[engine]
    with timed(seconds, "清理伴奏"):
        backing = resing.clean_backing(given["backing"])
    shutil.move(made, out / "vocal.wav")
    used = how.uses - (set() if curve else {"curve"}) | ({"loudness"} if finish and engine == "soulx" else set())
    lines = [x for x in new["lines"] if x["chars"]]
    return save(out / "take.json", dict(
        version=VERSION, program=program(), steps=re.findall(r"^== \S+ (\S+)", log.read_text(encoding="utf-8"), re.M) if log.exists() else [], left_out=left_out,
        engine=engine, model=how.name, vocal="vocal.wav", backing=str(backing), features=str(Path(features).resolve()), voice=str(voice or ""),
        settings=dict(seed=seed, shift=shift, follow=follow, guidance=guidance, finish=finish, card=job.card), used=[v for k, v in FEATURES.items() if k in used],
        lost=[v for k, v in FEATURES.items() if k not in used], lyrics=given.get("lyrics"), not_sung=[[k["start"], k["end"], k.get("why") or "没有词"] for k in song["kept"]],
        not_sung_is="没有声音" if voice else "原唱的录音", lines_without_curve=[lines[n]["text"] for n in plain],
        # what scripts/eval asks for
        lines=[x["text"] for x in lines], times=[[x["chars"][0]["start"], x["chars"][-1]["end"]] for x in lines],
        readings=[c["pinyin"] for x in lines for c in x["chars"]], changed=[
            i for i, (x, y) in enumerate(zip(lines, (x for x in song["lines"] if x["chars"]))) if x["text"] != y["text"]],
        seconds=dict(seconds, 合计=round(time.time() - began, 1)), **job.notes))


def batch(tasks, out, tell=print):
    """Every take of a list, one after the other. Returns the rows of summary.json; a failed one has `error`."""
    out, rows, names = Path(out).resolve(), [], [t["name"] for t in tasks]
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[\w-]+", n) for n in names):
        raise ValueError("每个任务要有不同的 name，只用字母、汉字、数字、下划线和减号。")
    out.mkdir(parents=True, exist_ok=True)
    for n, task in enumerate(tasks, 1):
        task, name = dict(task), task["name"]
        want, began, row = {k: v for k, v in task.items() if k != "name"}, time.time(), dict(name=name)
        folder = out / name
        try:
            if (folder / "take.json").exists() and (folder / "task.json").exists() and load(folder / "task.json") == want:
                take = load(folder / "take.json")
                row.update(kept=True)
            else:
                while jobs.BUSY.exists():  # the pages go first
                    time.sleep(3)
                began = time.time()
                del task["name"]
                text = {k: Path(task.pop(k)).read_text(encoding="utf-8-sig") for k in ("lyrics", "words") if k in task}
                features = extract(task.pop("song"), text.pop("lyrics", None), **{k: task.pop(k) for k in ("vocals", "backing", "timeline") if k in task})
                (folder / "take.json").unlink(missing_ok=True)
                take = load(sing(features, folder, **text, **task))
                save(folder / "task.json", want)
            row.update(take=str(folder / "take.json"), steps=take["seconds"])
        except (ValueError, KeyError, TypeError, OSError, resing.Rejected) as exc:
            row.update(error=f"缺少 {exc}" if isinstance(exc, KeyError) else str(exc))
        row["seconds"] = round(time.time() - began, 1)
        rows.append(row)
        save(out / "summary.json", rows)
        tell(f"{n}/{len(tasks)} {name}：{'没做成，' + row['error'].splitlines()[0] if 'error' in row else '已有，跳过' if row.get('kept') else '做好了'}，{row['seconds']:.0f} 秒")
    return rows


def main():
    ap = argparse.ArgumentParser(prog="songstudio.resinger")
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("extract")
    for name in ("source", "words", "out"):
        one.add_argument(name, type=Path, **(dict(nargs="?") if name != "source" else {}))
    for name in ("vocals", "backing", "timeline"):
        one.add_argument(f"--{name}", type=Path)
    two = sub.add_parser("sing")
    two.add_argument("features", type=Path)
    two.add_argument("out", type=Path)
    for name in ("words", "target"):
        two.add_argument(f"--{name}", type=Path)
    two.add_argument("--voice")
    two.add_argument("--read", action="append", default=[], help="reading of a phrase, e.g. 著意='zhuo2 yi4'")
    two.add_argument("--shift", type=int, default=0)
    two.add_argument("--follow", choices=("curve", "score"), default="curve")
    two.add_argument("--engine", choices=ENGINES, default="soulx")
    two.add_argument("--seed", type=int, default=1267)
    two.add_argument("--guidance", type=float)
    two.add_argument("--finish", action=argparse.BooleanOptionalAction, help="loudness and treble after the original")
    two.add_argument("--listen", action=argparse.BooleanOptionalAction, help="hear new words and sing unclear passages again")
    many = sub.add_parser("batch")
    many.add_argument("tasks", type=Path)
    many.add_argument("out", type=Path)
    a = vars(ap.parse_args())
    if a["what"] == "batch":
        try:
            rows = batch(load(a["tasks"]), a["out"], lambda text: print(text, flush=True))
        except (ValueError, KeyError) as exc:
            raise SystemExit(f"错误：{exc}") from None
        raise SystemExit(1 if any("error" in r for r in rows) else 0)
    while jobs.BUSY.exists():  # the pages go first
        time.sleep(3)
    try:
        if a.pop("what") == "extract":
            found = extract(a["source"], a["words"].read_text(encoding="utf-8-sig") if a["words"] else None, a["out"], a["vocals"], a["backing"], a["timeline"])
            if said := layers(found):
                print("注意：" + said, file=sys.stderr)
            print(found)
        else:
            if a["words"]:
                a["words"] = a["words"].read_text(encoding="utf-8-sig")
            print(sing(**a, tell=lambda n: print("重唱", n, flush=True)))
    except (ValueError, resing.Rejected) as exc:
        raise SystemExit(f"错误：{exc}") from None


if __name__ == "__main__":
    main()
