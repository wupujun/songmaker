"""New words on the original melody: separate, time and transcribe, check, rewrite, sing, mix.

Everything runs without the user. The heavy steps are subprocesses in the Seed-VC environment
(scripts/resing); this module only orders them, caches what can be reused and explains failures.
No torch here.
"""
import contextlib
import hashlib
import html
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from . import deepseek, jobs, lyrics_online, phrasing, rewrite, tianci, voice_bank, voice_style
from .config import DATA_DIR, OUT_DIR, SCRIPTS_DIR, SEEDVC_DIR
from .gpu import freest_gpu
from .util import FFMPEG

TOOLS = SCRIPTS_DIR / "resing"
SINGER = DATA_DIR / "models/soulx/SoulX-Singer"
ALIGNER = DATA_DIR / "models/hubertfa/model/1218_hfa_model_new_dict"
CACHE = DATA_DIR / "resing"
LISTENER = DATA_DIR / "models/asr/Qwen3-ASR-1.7B"
AUTO, GIVEN, SAME = "自动写新词", "用我写的新歌词", "唱原词"
CHECK = 15  # seconds to look at the recognised words of the song
PUBLISHED = .6  # published lyrics must explain this share of what was heard
NUDGE = .1  # correct an onset by at most this many seconds; larger steps distort the syllables around it
GOOD = .95  # share of syllables on time and in tune above which a take is not sung again
REVIEW = 30  # seconds to look at new words before they are sung
# Why a passage keeps the original voice. For the first group, listening again may find better words.
WORDS = {"歌词没写": "唱了歌词里没有的内容", "歌词不符": "写的词和唱的对不上", "漏词": "写的词和唱的对不上",
         "字时长": "写的词和唱的对不上", "太长": "这句的起止没对准", "重复句不一致": "这句的起止没对准"}
VOCABLE = re.compile(r"(?<![一-鿿\[])(?:[啦呜噢喔哦啊嗯哼噜哒嘟]{2,}|啦)(?![一-鿿\]])")


class Rejected(Exception):
    """The lyrics and the recording do not fit; nothing was sung."""

    def __init__(self, message, song):
        super().__init__(message)
        self.song = song


# The steps every page shows, with the seconds they usually take for a song of 4.5 minutes.
STEPS = [("分离人声和伴奏", 20), ("对齐原歌词，提取时间线和简谱，等你核对", 75), ("写新歌词，核对字数，等你过目", 110),
         ("用原唱音色重唱", 145), ("混回原伴奏，复查并修正", 110)]
BLANK = dict(title="", mode="", status="idle", step=0, times={}, began=0., since=0., scale=1., detail="", message="",
             vocals=None, backing=None, sheet="", audio=None, fresh="", wait=None, song={}, ended=0.)


class Board:
    """The latest run as every open page shows it. Kept on disk, so it survives a restart of the studio."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        try:
            self.now = BLANK | json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.now = dict(BLANK)
        if self.now["status"] == "running":  # the studio went away in the middle
            self.now.update(status="failed", wait=None, message="SongMaker 在这一步被关闭。选同一首歌，再点一次「开始重唱」，会从这一步接着做。")

    def show(self, **changes):
        with self.lock:
            self.now = self.now | changes
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{uuid4().hex}.tmp")
            tmp.write_text(json.dumps(self.now, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def begin(self, title, mode, detail=""):
        t = time.time()
        self.show(**BLANK | dict(song=self.now["song"], title=title, mode=mode, status="running", began=t, since=t, detail=detail))

    def go(self, step, **changes):
        now, t = self.now, time.time()
        times = now["times"] | ({str(now["step"]): t - now["since"]} if now["step"] else {})
        self.show(step=step, since=t, times=times, detail="", **changes)

    def end(self, status, message, **changes):
        now = self.now
        if now["status"] == "running":
            self.show(status=status, message=message, wait=None, ended=time.time(), times=now["times"] | {str(now["step"]): time.time() - now["since"]}, **changes)

    def choose(self, sync=False, **song):
        """Remember the chosen song (file, upload, key, words) for pages opened later. sync: fill it in on open pages too."""
        old = self.now["song"]
        # The result of another song would only confuse.
        clean = self.now["status"] != "running" and any(old.get(k) != song.get(k) for k in ("file", "upload" if song.get("upload") else "key"))
        self.show(**(BLANK if clean else {}) | dict(song=song | dict(rev=old.get("rev", 0) + bool(sync))))

    # Words wait here to be looked at: kind "old" for the words of the song, "new" for the ones to sing.
    # The clock runs in the studio, not in a page.
    def ask(self, kind, words, text, touched=False):
        self.show(wait=dict(kind=kind, old=words, text=text, touched=touched, problems=[],
                            until=time.time() + (CHECK if kind == "old" else REVIEW)),
                  **(dict(fresh=text) if kind == "new" else {}))

    def edit(self, kind, text):
        """Typing stops the clock."""
        with self.lock:
            wait = self.now["wait"]
        if wait and wait["kind"] == kind and text != wait["text"]:
            self.show(wait=wait | dict(text=text, touched=True, pasted=not text or wait.get("pasted", False), problems=fit(wait["old"], text)[1] if kind == "new" else []),
                      **(dict(song=self.now["song"] | dict(words=text)) if kind == "old" else {}))

    def confirm(self, kind, text):
        """Accept the words, or return what is wrong with them. None: nothing is waiting."""
        wait = self.now["wait"]
        if not wait or wait["kind"] != kind:
            return None
        text, problems = fit(wait["old"], text) if kind == "new" else (text, [] if phrases(text) else ["请先粘贴歌词。"])
        self.show(wait=wait | (dict(problems=problems, touched=True) if problems else dict(text=text, problems=[], go=True)))
        return problems

    def answer(self, seen=None):
        """Wait until the words are confirmed, or until the time is up and nobody touched them."""
        while True:
            jobs.checkpoint()
            wait = self.now["wait"]
            if seen:
                seen(wait)
            if wait.get("go") or not wait["touched"] and time.time() >= wait["until"]:
                self.show(wait=None, **(dict(fresh=wait["text"]) if wait["kind"] == "new" else {}))
                return wait["text"]
            time.sleep(.2)

    def review(self, words, draft):
        """The new words, after the user had a look. draft keeps edits over a restart."""
        saved = json.loads(draft.read_text(encoding="utf-8"))

        def keep(wait):
            nonlocal saved
            now = dict(text=wait["text"], touched=wait["touched"])
            if now != saved:
                saved = now
                draft.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        self.ask("new", words, saved["text"], saved["touched"])
        try:
            return self.answer(keep)
        except jobs.Cancelled:
            draft.unlink(missing_ok=True)  # the next try gets other words
            raise

    def waiting(self, kind="new"):
        """The line above the words that wait."""
        wait = self.now["wait"]
        if not wait or wait["kind"] != kind:
            return ""
        if wait["problems"]:
            rows = "".join(f"<li>{html.escape(p)}</li>" for p in wait["problems"][:8])
            head = "已停止倒计时。" + ("这几句字数和原词不同，改好才能继续：" if kind == "new" else "")
            return f"<div class='rs-wait rs-wrong'><b>{head}</b><ul>{rows}</ul></div>"
        left = f"{max(0, wait['until'] - time.time()):.0f} 秒"
        if kind == "old":
            if wait["touched"]:
                return "<div class='rs-wait'><b>已停止倒计时。</b>改好或粘贴好原歌词后，点「确认，继续」，会重新对齐。</div>"
            return (f"<div class='rs-wait'><b>{left}</b>后自动继续。请核对下面的原歌词和时间：有错可以直接改，"
                    "也可以点「取消，粘贴标准歌词」。一动手就停止倒计时。</div>")
        if wait["touched"]:
            return "<div class='rs-wait'><b>已停止倒计时。</b>字数都对，改完后点「改好了，继续」。</div>"
        return f"<div class='rs-wait'><b>{left}</b>后自动开始演唱。想改就直接在下面改，一动手就停止倒计时。</div>"

    def left(self):
        """Seconds that remain, estimated from the usual times and the count of sung parts."""
        now = self.now
        used, usual = time.time() - now["since"], [n * now["scale"] for _, n in STEPS]
        here = usual[max(now["step"], 1) - 1]
        m = re.match(r"(\d+)/(\d+)", now["detail"])
        rest = here * (1 - (int(m[1]) - 1) / int(m[2])) if m else max(here - used, 5)
        if now["wait"]:
            rest = max(now["wait"]["until"] - time.time(), 0)
        return rest + sum(usual[max(now["step"], 1):])

    def steps(self):
        """The list of steps as HTML; the times move on every call while a run is on."""
        now = self.now
        if now["status"] == "idle":
            return ""
        rows = []
        for n, (name, _) in enumerate(STEPS, 1):
            if n == 3 and now["mode"] in (GIVEN, SAME):
                name = "核对你写的新歌词" if now["mode"] == GIVEN else "沿用原词"
            here = n == now["step"]
            state = "done" if n < now["step"] or now["status"] == "done" else now["status"] if here else "todo"
            used = now["times"].get(str(n))
            if state == "running":
                used = time.time() - now["since"]
            mark = dict(done="✓", running="✱", failed="✕", cancelled="–", todo="○")[state]
            extra = "" if not here or not now["detail"] or state == "done" else \
                f" · 第 {now['detail']} 段" if re.fullmatch(r"\d+/\d+", now["detail"]) else f" · {now['detail']}"
            rows.append(f"<li class='rs-{state}'><b>{mark}</b> {n}/5 {name}{extra}"
                        f"{'' if used is None else f'<small>{used:.0f} 秒</small>'}</li>")
        total = time.time() - now["began"] if now["status"] == "running" else sum(now["times"].values())
        head = f"《{html.escape(now['title'])}》"
        if now["status"] == "running":
            doing = f"第 {now['step']}/5 步" if now["step"] else html.escape(now["detail"])
            if now["wait"] and now["wait"]["touched"]:
                head += f"{doing} · 在等你改{'新' if now['wait']['kind'] == 'new' else '原'}歌词"
            else:
                head += f"{doing} · 已用 {total:.0f} 秒 · 预计还要约 {self.left():.0f} 秒"
        else:
            head += dict(done="已完成", failed="已停止", cancelled="已取消")[now["status"]] + f" · 用时 {total:.0f} 秒"
            head += time.strftime(" · %H:%M", time.localtime(now["ended"])) if now["ended"] else ""
        return f"<div class='rs-steps'><p>{head}</p><ul>{''.join(rows)}</ul></div>"


BOARD = Board(CACHE / "last.json")


def tidy(text):
    """Pasted lyrics without decoration: ~ between vocables, emoticons, stray symbols."""
    text = re.sub(r"(?<=[啦呜噢喔哦啊嗯哼噜哒嘟])[~～]+(?=[啦呜噢喔哦啊嗯哼噜哒嘟])", "", text or "")
    text = re.sub(r"[~～^_*＊#♪♫…]+", " ", text).replace("著", "着")
    return "\n".join(re.sub(r"[ \t\u3000]+", " ", row).strip() for row in text.splitlines()).strip()


def new_words(text, theme, song=None, write=None):
    """New words to the melody of a checked timeline; la-la and tags stay as they are."""
    marked = VOCABLE.sub(lambda m: f"[~{m.group()}]", text)

    def compose(words, theme):
        if deepseek.chosen():  # the program counts the characters; a failure is told, not hidden
            return rewrite.rewrite(words, theme, ask=deepseek.chat)
        try:
            return tianci.write(words, theme, song)
        except (ValueError, RuntimeError, ImportError) as exc:  # the plain way only counts characters
            print("填词：没有写成，改用旧写法。", exc, flush=True)
            jobs.checkpoint()
            return rewrite.rewrite(words, theme)
    return re.sub(r"\[~([^\]]*)\]", r"\1", (write or compose)(marked, theme))


def fit(old, new):
    """New words in the layout of the old ones: (text, []) or (new, what is wrong). Only the count of
    characters in each line matters; tags, pauses and punctuation are taken from the old words."""
    rows = [r for r in (old or "").splitlines() if rewrite.phrases(r)]
    mine = [r for r in (new or "").splitlines() if rewrite.phrases(r)]
    if len(rows) != len(mine):
        return new, [f"原词有 {len(rows)} 句，现在有 {len(mine)} 句。请保持一句一行。"]
    problems, words = [], []
    for n, (a, b) in enumerate(zip(rows, mine), 1):
        parts, have = rewrite.phrases(a), "".join(rewrite.phrases(b))
        need = sum(map(len, parts))
        if len(have) != need:
            problems.append(f"第 {n} 句「{b.strip()}」：需要 {need} 个字，现在 {len(have)} 个。")
        elif have != "".join(parts) and not re.fullmatch(r"[\u3400-\u9fff]+", have) and re.fullmatch(r"[\u3400-\u9fff]+", "".join(parts)):
            problems.append(f"第 {n} 句「{b.strip()}」：请只用汉字。")
        for p in parts:
            words.append(p if VOCABLE.fullmatch(p) else have[:len(p)])
            have = have[len(p):]
    if problems:
        return new, problems
    left = iter(words)
    return rewrite.TOKEN.sub(lambda m: m.group() if m.group().startswith("[") else next(left), old), []


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02}"


def tonic(key):
    """MIDI pitch class of do for a key such as "G major" or "A minor" (relative major)."""
    m = re.match(r"\s*([A-Ga-g])\s*([#♯b♭]?)\s*(.*)", key or "")
    if not m:
        return 0
    pc = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[m[1].upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m[2], 0)
    return (pc + (3 if m[3].lower().startswith("min") or m[3] == "m" else 0)) % 12


def degree(midi, do=0):
    """Numbered notation; dots above or below give the octave around middle C."""
    octave, step = divmod(midi - 60 - do, 12)
    name = ["1", "#1", "2", "#2", "3", "4", "#4", "5", "#5", "6", "#6", "7"][step]
    return name + ("\u0307" * octave if octave > 0 else "\u0323" * -octave)


def explain(song):
    """What went wrong, for someone who knows the song and not the program."""
    lines, rows, seen = song["lines"], [], set()

    def name(n):
        return f"第 {n + 1} 句「{lines[n]['text']}」（{clock(lines[n]['start'])}）"
    for p in song["problems"]:
        n, kind = p["line"], p["kind"]
        if n is None:
            if kind == "漏唱段":
                rows.append(f"{clock(p['start'])}–{clock(p['end'])} 有人声，但歌词没有写。")
            continue
        if n in seen:
            continue
        seen.add(n)
        kinds = {q["kind"] for q in song["problems"] if q["line"] == n}
        if kinds & {"漏词", "字时长"}:
            why = "附近有歌词没写的声音，或者漏了字"
        elif kinds & {"歌词不符", "无人声", "重复句不一致"}:
            why = "写的词和实际唱的对不上"
        else:
            why = "没能可靠地听出旋律"
        rows.append(f"{name(n)}：{why}。")
    return rows


def failure_text(song):
    rows = explain(song)
    more = f"\n- 另有 {len(rows) - 8} 处" if len(rows) > 8 else ""
    return ("**已停止，没有生成歌曲：大部分原歌词和录音对不上。** 个别句子对不上时会保留原声继续做，这次对不上的太多。\n\n" +
            "\n".join("- " + r for r in rows[:8]) + more +
            "\n\n请在「原歌词」里粘贴这首歌的标准歌词，再点「开始重唱」。")


def reason(k):
    """Why a passage keeps the original voice, or nothing to say about it."""
    if not k.get("why"):
        return ""
    return WORDS.get(k["why"], "没能可靠地听出旋律") + (f"：{k['text']}" if k.get("text") else "")


def sheet(song, old=None, key="", marks=None, about=()):
    """Read-only line timeline and numbered notation. marks: {line text: note} for lines to look at.
    about: sentences on how the lyrics were fitted to the recording."""
    if isinstance(song, str):  # only the words so far
        rows = "".join(f"<div class='rs-row'><div>{html.escape(r)}</div></div>" for r in song.splitlines() if r.strip())
        return f"<div class='rs-sheet'><p>原歌词，正在对时间</p>{rows}</div>"
    do = tonic(key)
    bad = {p["line"] for p in song.get("problems", [])}
    out, first, last = [], 0, None
    kept = sorted(song.get("kept", []), key=lambda k: k["start"])

    def time_of(a, b):
        nonlocal last
        gap = "" if last is None else f"<small>隔 {max(0, a - last):.1f} 秒</small>"
        last = b
        return f"<b>{clock(a)}–{clock(b)}{gap}</b>"

    def keep(k):
        return (f"<div class='rs-row rs-kept{' rs-look' if k.get('why') else ''}'>{time_of(k['start'], k['end'])}"
                f"<div>保留原声<small>{html.escape(reason(k))}</small></div></div>")
    for n, line in enumerate(song["lines"]):
        while kept and kept[0]["before"] <= first:
            out.append(keep(kept.pop(0)))
        cells = "".join("<span class='rs-c'><i class='%s'>%s</i>%s</span>" % (
            "rs-slur" if len(c["notes"]) > 1 else "", " ".join(degree(x["midi"], do) for x in c["notes"]) or "–",
            html.escape(c["text"])) for c in line["chars"])
        note = f"原词：{old['lines'][n]['text']}" if old else (marks or {}).get(line["text"], "")
        look = " rs-bad" if n in bad else " rs-look" if note and not old else ""
        out.append(f"<div class='rs-row{look}'>{time_of(line['start'], line['end'])}"
                   f"<div>{cells}{f'<small>{html.escape(note)}</small>' if note else ''}</div></div>")
        first += len(line["chars"])
    out += [keep(k) for k in kept]
    do_name = ["C", "♯C", "D", "♭E", "E", "F", "♯F", "G", "♭A", "A", "♭B", "B"][do]
    return (f"<div class='rs-sheet'><p>1 = {do_name} · 只读，时间是每句的起止和离上一句的间隔</p>"
            f"{''.join(f'<p class=rs-about>{html.escape(x)}</p>' for x in about)}{''.join(out)}</div>")


def unsure(song):
    """Notes for lines whose sound only loosely fits the words."""
    out = {}
    for line in song["lines"]:
        scores = sorted(c["score"] for c in line["chars"] if "score" in c)
        if scores and scores[len(scores) // 2] < .05:
            out[line["text"]] = "不太确定，请核对"
    return out


def without(words, dropped, given=None):
    """Replace lines that could not be used by [原声]; drops the same rows from the user's new words.

    dropped counts lines the way the timeline does: rows of only la-la do not count.
    """
    rows, new = [], [r for r in (given or "").splitlines() if phrases(r)]
    sung = row = 0
    for r in re.sub(r"(\[[^\]\n]*\])", r"\n\1\n", words).splitlines():
        r = r.strip()
        if not r:
            continue
        if phrases(r):
            if not all(VOCABLE.fullmatch(p) for p in phrases(r)):
                if sung in dropped:
                    r = "[原声]"
                    if row < len(new):
                        new[row] = None
                sung += 1
            row += 1
        rows.append(r)
    return "\n".join(rows), "\n".join(r for r in new if r)


def rebuild(song, fills):
    """The words of a timeline again as text, with newly heard rows in passages that had none.

    fills: {(start, end) of a kept passage: rows}
    """
    out, first = [], 0
    kept = sorted(song["kept"], key=lambda k: k["start"])

    def passage(k):
        out.extend(fills.get((k["start"], k["end"])) or ["[原声]"])
    for line in song["lines"]:
        text, row = [c["text"] for c in line["chars"]], ""
        stops, n = set(), 0
        for p in line["text"].split():
            stops.add(n)
            n += len(p)
        for i, c in enumerate(text):
            while kept and kept[0]["before"] <= first + i:
                if row:
                    out.append(row)
                    row = ""
                passage(kept.pop(0))
            row += (" " if i in stops and row else "") + c
        out.append(row)
        first += len(text)
    for k in kept:
        passage(k)
    return "\n".join(out)


CSS = """
.rs-sheet {max-height:420px;overflow-y:auto;padding:4px 10px}
.rs-sheet p {color:#a7a7bf;font-size:13px;margin:4px 0}
.rs-sheet p.rs-about {color:#f0c674}
.rs-row {display:flex;gap:14px;padding:7px 4px;border-bottom:1px solid #25253a}
.rs-row>b {flex:0 0 92px;color:#a7a7bf;font-weight:500;font-size:13px;font-variant-numeric:tabular-nums}
.rs-c {display:inline-flex;flex-direction:column;align-items:center;margin:0 5px 2px 0}
.rs-c i {font-style:normal;font-size:12px;color:#bbb0ff;white-space:nowrap;border-top:1px solid transparent}
.rs-c i.rs-slur {border-top-color:#8271ff}
.rs-row small {display:block;color:#a7a7bf}
.rs-look {background:#332c1c}
.rs-look div>small {color:#f0c674}
.rs-kept {color:#a7a7bf}
.rs-bad {background:#36212b}
.rs-song {padding:10px 12px;border-left:3px solid #8271ff;background:#1b1b2a;border-radius:6px}
.rs-song small {color:#a7a7bf;margin-left:8px}
.rs-wait {padding:10px 12px;background:#2a2547;border-radius:6px}
.rs-wait>b {color:#fff}
.rs-wait ul {margin:6px 0 0;padding-left:20px}
.rs-wrong {background:#36212b}
body:has(#tab-reference-button[aria-selected=true]) #made {display:none!important}
.rs-steps {padding:8px 12px}
.rs-steps p {margin:0 0 6px;font-weight:600}
.rs-steps ul {list-style:none;margin:0;padding:0}
.rs-steps li {padding:3px 0;color:#a7a7bf}
.rs-steps li b {display:inline-block;width:20px}
.rs-steps li small {margin-left:10px;color:#a7a7bf}
.rs-steps li.rs-done b {color:#7ed6a5}
.rs-steps li.rs-running {color:#fff}
.rs-steps li.rs-running b {color:#bbb0ff}
.rs-steps li.rs-failed,.rs-steps li.rs-failed b {color:#ffa7af}
"""


def phrases(text):
    return rewrite.phrases(text or "")


def summary(report):
    return (f"准时 {report['on_time']:.0%}，音准 {report['in_tune']:.0%}，"
            f"与原唱音色相似度 {report['similarity']:.2f}（仅供参考）。" + (f"自动验收：{report['found']}" if report.get("found") else ""))


def lrc(song):
    def stamp(t):
        cs = round(t * 100)
        return f"[{cs // 6000:02}:{cs // 100 % 60:02}.{cs % 100:02}]"
    return "\n".join(stamp(x["start"]) + x["text"] for x in song["lines"])


FLOOR = 1200  # MB of system memory that must stay free


def free_memory():
    """MB of system memory still available."""
    with open("/proc/meminfo", encoding="ascii") as f:
        return next(int(row.split()[1]) // 1024 for row in f if row.startswith("MemAvailable"))


def ready():
    for path in (SINGER / "model.pt", ALIGNER / "model.onnx", SEEDVC_DIR / ".venv/bin/python"):
        if not path.exists():
            raise ValueError(f"缺少重唱需要的模型或环境：{path.name}")


def call(script, *args, tell=None, log, ok=(0,), gpu=False, listen=False):
    """Run one tool. Passes on its 重唱 n/m lines, stops it when the user cancels, keeps a log.

    gpu: True takes the card with the most free memory, a string is the index of a card.
    listen: the tool needs the ACE-Step environment, where Qwen3-ASR runs, instead of the Seed-VC one.
    """
    models = DATA_DIR / "models"
    python = sys.executable if listen else SEEDVC_DIR / ".venv/bin/python"
    env = dict(os.environ, PYTHONUNBUFFERED="1", SEEDVC_DIR=str(SEEDVC_DIR), PYTHONPATH=os.pathsep.join(map(str, (
        TOOLS, SINGER, models / "soulx/deps", models / "soulx/rosdeps", models / "soulx/pydeps", models / "hubertfa/pydeps") if not listen else (TOOLS, models / "asr/pydeps"))))
    env["CUDA_VISIBLE_DEVICES"] = gpu if isinstance(gpu, str) else freest_gpu() if gpu else ""
    jobs.checkpoint()
    rows = []
    proc = subprocess.Popen([str(python), "-W", "ignore", str(TOOLS / "run.py"), script, *map(str, args)],
                            cwd=SINGER, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace", start_new_session=True)

    def read():
        with open(log, "a", encoding="utf-8") as f:
            began = time.time()
            f.write(f"== {time.strftime('%H:%M:%S')} {script}\n")
            for row in proc.stdout:
                f.write(f"{time.time() - began:6.1f} {row}")
                rows.append(row.rstrip())
                if tell and row.startswith("重唱 "):
                    tell(row.strip()[3:])
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while True:
            try:
                proc.wait(.1)
                break
            except subprocess.TimeoutExpired:
                jobs.checkpoint()
                # Stop this tool before the system runs out: that would take the whole studio down.
                if free_memory() < FLOOR:
                    raise ValueError("电脑内存不足，已停止这次重唱，没有保存。请关闭其他占内存的程序后再试。")
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
        reader.join(5)
    if proc.returncode not in ok:
        told = next((r[3:] for r in reversed(rows) if r.startswith("错误：")), None)
        raise ValueError(told or f"这一步没有完成（{script}），详情见 {log}")
    return proc.returncode


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def stems(source, folder):
    """Separated vocals and backing, kept for the next run on the same song. Small copies for listening."""
    dest = folder / "stems"
    if not dest.is_dir():
        tmp = folder / f"split-{uuid4().hex}"
        try:
            made = phrasing.split(source, tmp)
            for name in ("vocals", "no_vocals"):
                subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(made / f"{name}.wav"), "-b:a", "192k",
                                str(made / f"{name}.mp3")], check=True)
            made.rename(dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return dest / "vocals.wav", dest / "no_vocals.wav"


def clean_backing(backing):
    """The backing without what the first separation left of the singer, mostly hissing consonants.

    Under the same words the old voice hides them. Under new words they stand out as noise.
    """
    backing = Path(backing)
    dest = backing.with_name(f"{backing.stem}-clean.wav")
    if not dest.exists():
        tmp = backing.with_name(f"split-{uuid4().hex}")
        try:
            (phrasing.split(backing, tmp) / "no_vocals.wav").replace(dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return dest


def keep_voice(source, vocals):
    """The singer of every analysed song goes on the voice list, whatever becomes of the song."""
    try:
        voice_bank.keep(source, vocals)
        voice_style.remember(source)
    except Exception as e:  # never a reason to stop the song
        print("没能把歌手的声音存进列表：", e, file=sys.stderr)


def home(source):
    """Folder with everything that can be reused for this recording."""
    with open(source, "rb") as f:
        folder = CACHE / hashlib.file_digest(f, "sha256").hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def hear(vocals, folder, log, windows=None):
    """Rows of words heard in the vocals: [{start, end, rows}]. Needs about 6 GB of video memory."""
    tmp = folder / f"{uuid4().hex}.tmp"
    try:
        call("transcribe", LISTENER, vocals, tmp, *(["--windows", json.dumps(windows)] if windows else []),
             log=log, gpu=True, listen=True)
        return json.loads(tmp.read_text(encoding="utf-8"))
    finally:
        tmp.unlink(missing_ok=True)


def heard(source, gpu=contextlib.nullcontext):
    """File with the rows heard in a song, or None when the listening model is not installed."""
    if not (LISTENER / "config.json").exists():
        return None
    folder = home(source)
    out = folder / f"heard-{digest((TOOLS / 'transcribe.py').read_bytes())}.json"
    if not out.exists():
        with gpu():
            vocals = stems(source, folder)[0]
            keep_voice(source, vocals)
            found = hear(vocals, folder, folder / "log.txt")
        out.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    return out


def match(words, found, folder, log):
    """How pasted or published lyrics fit what was heard; see lyric_match.py."""
    text, tmp = folder / f"{uuid4().hex}.txt", folder / f"{uuid4().hex}.tmp"
    try:
        text.write_text(words, encoding="utf-8")
        call("lyric_match", text, found, tmp, log=log)
        return load(tmp)
    finally:
        text.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def published(source, file, seconds=None, gpu=contextlib.nullcontext, search=lyrics_online.search):
    """Published lyrics of this song as (words, where from), or None. What was heard decides whether it is the same song."""
    if not lyrics_online.enabled() or not (options := search(file, seconds)):
        return None
    found, folder = heard(source, gpu), home(source)
    if not found:
        return None
    rated = [(match(x["words"], found, folder, folder / "log.txt")["fit"], -n, x) for n, x in enumerate(options)]
    fit, _, best = max(rated, key=lambda r: r[:2])
    print(f"查歌词：{len(options)} 份，最吻合 {fit:.0%}", flush=True)
    return (tidy(best["words"]), f"网上查到的歌词（LRCLIB：{best['title']} - {best['artist']}），和听写吻合 {fit:.0%}。") if fit >= PUBLISHED else None


def recognise(source, gpu=contextlib.nullcontext):
    """Words of a song without reference lyrics, or "" when the listening model is not installed."""
    found = heard(source, gpu)
    return "\n".join(r for x in load(found) for r in x["rows"]) if found else ""


def arrange(source, vocals, words, folder, log, gpu, tell=lambda text: None):
    """Fit lyrics the user gave to this recording: repeats, left out lines, order. Times only come from the recording.

    Returns (timeline, words, notes for lines, sentences on what was changed).
    """
    tell("听一遍，和歌词比对")
    fitted = dict(text=words, notes={}, changes=[])
    try:
        if found := heard(source, gpu):
            fitted = match(words, found, folder, log)
    except ValueError as exc:  # the lyrics may well fit as they are
        print("重唱：没能听写比对，按粘贴的歌词对齐。", exc, flush=True)
    tell("对齐")
    best = timeline(vocals, fitted["text"], folder, log)
    # Not a clean fit and not sure of the match: the order as pasted may be the right one. Aligning a wrong order takes minutes.
    if fitted["text"] != words and fitted.get("fit", 0) < .8 and loss(load(best)) > 3:
        plain = timeline(vocals, words, folder, log)
        if loss(load(plain)) < loss(load(best)) - .5:
            return plain, words, fitted["notes"], []
    return best, fitted["text"], fitted["notes"], fitted["changes"]


def timeline(vocals, words, folder, log, script="auto_timeline"):
    """Checked timeline of the original words. The same words are never aligned twice."""
    tools = [(TOOLS / f"{n}.py").read_bytes() for n in dict.fromkeys(("align_core", "auto_timeline", "hfa_align", "line_score", script))]
    out = folder / f"{'timeline' if script == 'auto_timeline' else script}-{digest(words, *tools)}.json"
    if not out.exists():
        text, tmp = folder / f"{uuid4().hex}.txt", folder / f"{uuid4().hex}.tmp"
        try:
            text.write_text(words, encoding="utf-8")
            call(script, ALIGNER, vocals, text, tmp, log=log, ok=(0, 2))
            tmp.rename(out)
        finally:
            text.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
    return out


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def loss(song):
    """Seconds of singing that the words do not cover."""
    return sum(k["end"] - k["start"] for k in song["kept"] if k.get("why")) if song["passed"] else 1e9


def mend(vocals, words, folder, log, gpu, tell=lambda text: None, rounds=2):
    """Listen again to passages the recognised words do not fit, and align again. Returns (timeline, words, notes)."""
    best, notes = timeline(vocals, words, folder, log), {}
    for n in range(rounds):
        song = load(best)
        gaps = [(k["start"], k["end"]) for k in song["kept"] if k.get("why") in WORDS and k["end"] - k["start"] > 1]
        if not song["passed"] or not gaps:
            break
        tell(f"第 {n + 1} 次补听 {len(gaps)} 处")
        with gpu():
            found = hear(vocals, folder, log, [[max(0, a - .3), b + .3] for a, b in gaps])
        fills = {g: x["rows"] for g, x in zip(gaps, found) if any(phrases(r) for r in x["rows"])}
        more = rebuild(song, fills)
        if not fills or more == words:
            break
        tell("重新对齐")
        trial = timeline(vocals, more, folder, log)
        if loss(load(trial)) >= loss(song) - .5:
            break
        best, words = trial, more
        notes |= {" ".join(phrases(r)): "自动补听的，请核对" for rows in fills.values() for r in rows if phrases(r)}
    return best, words, notes


def produce(source, words, mode=AUTO, theme="", given="", key="", board=None, gpu=contextlib.nullcontext,
            listen=None, hearing=None, origin=""):
    """The whole job. Raises Rejected when the lyrics and the recording do not fit.

    gpu() returns a context that reserves the graphics cards. listen() is one with room for the listening
    model; pass it when the words were recognised by the program, so that gaps can be filled. hearing() is the same
    for words the user gave: they are fitted to what is sung in this recording. A run that broke off continues where it
    stopped when it is started again with the same input. Returns mix, clean, words, song, old, report.
    """
    ready()
    board = board or Board(OUT_DIR / f"{uuid4().hex}.board")
    words = tidy(words)
    if mode == GIVEN:
        given, problems = fit(words, tidy(given))
        if problems:
            raise ValueError("新歌词的字数和原词不同。" + " ".join(problems[:8]))
    folder = home(source)
    tools = [p.read_bytes() for p in sorted(TOOLS.glob("*.py"))]
    work = folder / f"run-{digest(words, mode, theme or '', tidy(given) if mode == GIVEN else '', *tools)}"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "log.txt"
    board.go(1, sheet=sheet(words))
    if not (folder / "stems").is_dir():
        with gpu():
            stems(source, folder)
    vocals, backing = stems(source, folder)
    keep_voice(source, vocals)
    jobs.checkpoint()
    tracks = {k: str(p.with_suffix(".mp3")) for k, p in (("vocals", vocals), ("backing", backing)) if p.with_suffix(".mp3").exists()}
    board.go(2, **tracks)
    settled = work / "original.json"  # the words after the user had a look
    about = []
    if settled.exists():
        words, notes, *rest = load(settled)
        about = rest[0] if rest else []
        checked = timeline(vocals, words, folder, log)
    elif listen:
        checked, words, notes = mend(vocals, words, folder, log, listen, lambda text: board.show(detail=text))
        board.show(detail="")
    elif hearing:
        checked, words, notes, about = arrange(source, vocals, words, folder, log, hearing, lambda text: board.show(detail=text))
        about = [origin] * bool(origin) + about
        board.show(detail="")
    else:
        checked, notes = timeline(vocals, words, folder, log), {}
    while True:
        old = load(checked)
        board.show(sheet=sheet(old, key=key, marks=unsure(old) | notes, about=about))
        if not old["passed"]:
            raise Rejected(failure_text(old), old)
        if settled.exists():
            break
        board.choose(sync=True, **board.now["song"] | dict(words=words))
        board.ask("old", words, words)
        last = {}
        seen = tidy(board.answer(last.update))
        if seen == words:
            settled.write_text(json.dumps([words, notes, about], ensure_ascii=False), encoding="utf-8")
            break
        words, notes, about = seen, {}, []
        board.show(sheet=sheet(words))
        if last.get("pasted") and (listen or hearing):  # other lyrics; small edits are taken as they are
            checked, words, notes, about = arrange(source, vocals, words, folder, log, listen or hearing,
                                                   lambda text: board.show(detail=text))
            board.show(detail="")
        else:
            checked = timeline(vocals, words, folder, log)
    if mode == GIVEN:
        given, problems = fit(words, given)
        if problems:
            raise ValueError("新歌词的字数和原词不同。" + " ".join(problems[:8]))
    if old["dropped"]:
        words, given = without(words, old["dropped"], given)
        if mode == GIVEN:
            given = fit(words, given)[0]
    board.go(3)
    target, text = checked, work / "lyrics.txt"
    if mode == SAME:
        fresh = words
    elif text.exists():
        fresh = text.read_text(encoding="utf-8")
    else:
        if mode == GIVEN:
            fresh = given
        else:
            draft = work / "draft.json"
            if not draft.exists():
                fresh = new_words(words, theme, old)
                draft.write_text(json.dumps(dict(text=fresh, touched=False), ensure_ascii=False), encoding="utf-8")
            fresh = board.review(words, draft)
        if not rewrite.same_layout(words, fresh):
            raise ValueError("新歌词的字数与原词不同，已停止，请重试。")
        text.write_text(fresh, encoding="utf-8")
    board.show(fresh="" if mode == SAME else fresh)
    if mode != SAME:
        target, tmp = work / "timeline.json", work / f"{uuid4().hex}.tmp"
        call("relyric", checked, text, tmp, log=log)
        tmp.replace(target)
    song = json.loads(target.read_text(encoding="utf-8"))
    board.go(4, sheet=sheet(song, None if mode == SAME else old, key))

    def sing(*more, to="sung"):
        with gpu():
            call("render_score", target, vocals, work / to, "--part", 1, "--parts", 1, "--voice", checked, *more,
                 tell=lambda n: board.show(detail=n), log=log, gpu=True)

    def check(name, sung="sung"):
        shutil.rmtree(work / name, ignore_errors=True)
        call("check_song", target, vocals, backing, work / sung, work / name, ALIGNER, log=log)
        return json.loads((work / name / "report.json").read_text(encoding="utf-8"))

    def fine(name, report, sung="sung"):
        """Whether a take needs no other: on time, in tune and accepted. Singing it again costs minutes for nothing."""
        if min(report["on_time"], report["in_tune"]) <= GOOD:
            return False
        try:
            call("accept", target, vocals, work / name, work / sung, log=log)
            return json.loads((work / name / "faults.json").read_text(encoding="utf-8"))["passed"]
        except (ValueError, OSError):
            return False
    sing()
    board.go(5)
    best, report = "song", check("song")
    if report["moves"] and not fine("song", report):  # some syllables came early or late: sing only those parts again
        moves = work / "moves.json"
        moves.write_text(json.dumps({k: max(-NUDGE, min(NUDGE, v)) for k, v in report["moves"].items()}), encoding="utf-8")
        try:
            takes = [("sung", "song")]
            for to, name, seed in (("sung2", "take2", 1267), ("sung3", "take3", 77)):
                shutil.rmtree(work / to, ignore_errors=True)
                shutil.copytree(work / "sung", work / to)  # parts without a correction are kept as they are
                sing("--nudge", moves, "--seed", seed, to=to)
                board.show(detail="")
                check(name, to)
                takes.append((to, name))
            call("pick_takes", target, work / "best", *(f"{work / a}:{work / b}" for a, b in takes), log=log)
            again = check("again", "best")
            if again["off_beat"] < report["off_beat"] and again["in_tune"] >= report["in_tune"] - .02:
                best, report = "again", again
        except ValueError as exc:  # the first version passed; do not lose it
            print("重唱：起音修正没有完成，保留第一版。", exc, flush=True)
    if report["on_time"] < .95 or report["in_tune"] < .85:
        shutil.rmtree(work)  # the next try starts with other words
        raise ValueError(f"重唱结果没有跟准原曲（准时 {report['on_time']:.0%}，音准 {report['in_tune']:.0%}），已停止，没有保存。")
    project = None
    try:  # what a later change of words, voice or mix starts from
        from . import edit
        takes_from = work / ("best" if best == "again" else "sung")
        if not (work / best / "faults.json").exists():
            call("accept", target, vocals, work / best, takes_from, log=log)
        project = edit.keep(vocals, backing, checked, target, takes_from, work / best,
                            [r for r in fresh.splitlines() if phrases(r)])
        report["found"] = edit.describe(edit.faults(work / best) if (work / best / "faults.json").exists() else [])
    except (ValueError, OSError) as exc:
        print("重唱：没能存下可修改的数据。", exc, flush=True)
    out = OUT_DIR / f"resing-{uuid4().hex}"
    out.mkdir(parents=True)
    for name in ("mix", "clean"):
        shutil.move(work / best / f"{name}.mp3", out / f"{name}.mp3")
    if log.exists():  # timings of every tool
        shutil.move(log, out / "log.txt")
    shutil.rmtree(work)
    return dict(mix=out / "mix.mp3", clean=out / "clean.mp3", words=fresh, song=song, old=old, report=report, project=project)
