"""Songs that are first locked as a score and then changed line by line. The composer is used only for the first drafts.

data/scores/<id>/project.json keeps words, description, drafts and the chosen voice; book/ keeps the score and its
versions, written by scripts/resing/score_book.py. No torch here.
"""
import html
import json
import re
import shutil
import time
from pathlib import Path
from uuid import uuid4

from . import direct, records, resing, score_fix
from .config import DATA_DIR, LIBRARY_DIR
from .util import clean_title

HOME = DATA_DIR / "scores"
TONICS = "C C# D Eb E F F# G Ab A Bb B".split()
KEYS = [f"{t} {m}" for m in ("major", "minor") for t in TONICS]
MOST = 40  # lines of a song
DESCRIBE = """你是华语流行歌的制作人。用户给出一首歌的完整歌词，歌词一个字也不能改。请为作曲模型写一份英文描述，并给歌词分段。
只输出 JSON：{"title":"歌名","caption":"英文描述，60 到 100 个词","bpm":整数,"key":"例如 D major 或 A minor","sections":[{"tag":"Verse 1","line":1}, ...]}
- caption 写清：风格、情绪随歌词的变化、独唱者的声音（一个人唱，咬字清楚，一个字一个音，句尾拉长，no harmonies, no ad-libs）、乐器和它们进来的时机、旋律的样子。不要提任何歌手、作品或作者的名字。
- sections 按歌词的意思分段，line 是这一段从第几句开始，从 1 数起，第一段的 line 必须是 1。tag 只用 Verse 1、Verse 2、Pre-Chorus、Chorus、Bridge、Outro。"""


def folder(key):
    if not re.fullmatch(r"[0-9a-z]{1,40}", key or ""):
        raise ValueError("请先选一首歌。")
    return HOME / key


def read(key):
    try:
        return json.loads((folder(key) / "project.json").read_text(encoding="utf-8"))
    except OSError:
        raise ValueError("找不到这首歌的谱子。") from None


def save(key, data):
    home = folder(key)
    home.mkdir(parents=True, exist_ok=True)
    tmp = home / "project.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(home / "project.json")


def songs():
    """[(label, id)], newest first. Songs converted for the tapping page live here too; they have no title and no score."""
    rows = sorted(HOME.glob("*/project.json"), key=lambda f: -f.stat().st_mtime)
    named = [(read(f.parent.name).get("title"), f.parent.name) for f in rows]
    return [(f"{title}{'' if locked(key) else '（还没锁谱）'}", key) for title, key in named if title]


def locked(key):
    return (folder(key) / "book/head").is_file()


def lines_of(text):
    """The words as the composer needs them: one phrase on each row, no punctuation, section tags kept."""
    out = []
    for row in (text or "").splitlines():
        row = row.strip()
        if re.fullmatch(r"\[[^\]]*\]", row):
            if not re.search(r"interlude|instrumental|solo|break|间奏|独奏", row, re.I):  # there the composer leaves words out
                out.append(row)
        else:
            out += [x for x in (re.sub(r"[^一-鿿A-Za-z0-9]", "", p) for p in re.split(r"[，。？！；：、,.?!;:\s/]+", row)) if x]
    return out


def sung(lyrics):
    return [r for r in lyrics.splitlines() if r.strip() and not r.startswith("[")]


def check(text):
    rows = lines_of(text)
    words = [r for r in rows if not r.startswith("[")]
    if not words:
        raise ValueError("请先贴上歌词。")
    if not direct.usable("\n".join(words)) or re.search(r"\d", "".join(words)):
        raise ValueError("锁谱目前只支持中文歌词，不能有英文字母或数字。")
    if len(words) > MOST:
        raise ValueError(f"最多 {MOST} 句，现在有 {len(words)} 句。")
    long = [w for w in words if len(w) > 14]
    if long:
        raise ValueError(f"“{long[0][:8]}…”这句太长，请在能换气的地方换行。")
    return rows


def describe(text, ask):
    """{title, lyrics, caption, bpm, key} for pasted words. Not one character of the words changes."""
    rows = check(text)
    words = [r for r in rows if not r.startswith("[")]
    said = ask(DESCRIBE, "\n".join(f"{i}. {w}" for i, w in enumerate(words, 1)))
    said = re.sub(r"<think>.*?</think>", "", said, flags=re.S)
    d = json.loads(said[said.find("{"):said.rfind("}") + 1])
    if len(rows) == len(words):  # tags that are there already stay
        tags = {}
        for s in d.get("sections") or []:
            tag = str(s.get("tag", "")) if isinstance(s, dict) else ""
            if re.fullmatch(r"Verse( \d)?|Pre-Chorus|Chorus|Bridge|Outro", tag) and str(s.get("line")).isdigit():
                tags[int(s["line"])] = tag
        tags.setdefault(1, "Verse 1")
        rows = ["[Intro]", *(r for i, w in enumerate(words, 1) for r in ([f"[{tags[i]}]", w] if i in tags else [w]))]
    try:
        bpm = min(140, max(50, int(float(d.get("bpm")))))
    except (TypeError, ValueError):
        bpm = 72
    key = str(d.get("key", ""))
    return dict(title=clean_title(d.get("title")) or words[0][:8], lyrics=layout(rows), caption=str(d.get("caption", "")).strip(),
                bpm=bpm, key=key if key in KEYS else "C major", seconds=score_fix.seconds(rows, bpm))


def layout(rows):
    """One text of the rows. An ending that has words is called a verse: [Outro] often stands for music without words."""
    verses = [int(n) for r in rows for n in re.findall(r"^\[Verse (\d+)\]$", r)]
    rows = [f"[Verse {max(verses, default=0) + 1}]" if re.fullmatch(r"\[(outro|尾奏|尾声)\]", r, re.I) and i + 1 < len(rows) and not rows[i + 1].startswith("[")
            else r for i, r in enumerate(rows)]
    return "\n".join(("\n" if r.startswith("[") and i else "") + r for i, r in enumerate(rows))


def new(title, text, caption, bpm, key, seconds):
    lyrics = layout(check(text))
    if not (caption or "").strip():
        raise ValueError("请先写一段描述，或者点「自动写描述」。")
    ident = uuid4().hex[:12]
    save(ident, dict(title=clean_title(title) or sung(lyrics)[0][:8], lyrics=lyrics, caption=caption.strip(), bpm=int(bpm), key=key,
                     seconds=int(seconds), takes=[], made=time.strftime("%Y-%m-%d %H:%M:%S")))
    return ident


def options(data):
    """The description is used as it is written: the composer may not rewrite it."""
    return dict(keyscale=data["key"], timesignature="4", use_cot_caption=False)


def keep_take(key, made, **more):
    data = read(key)
    name = f"take{len(data['takes']) + 1}.mp3"
    shutil.copyfile(made["path"], folder(key) / name)
    data["takes"].append(dict(file=name, seed=made.get("seed"), **more))
    save(key, data)
    return len(data["takes"])


def named(key):
    """[(name, number)] of the drafts and of the mended ones."""
    out, count = [], {}
    for n, t in enumerate(read(key)["takes"], 1) if key else []:
        if t.get("mends"):
            count[t["mends"]] = count.get(t["mends"], 0) + 1
            out.append((f"初版 {t['mends']} 修补 {count[t['mends']]}", n))
        else:
            out.append((f"初版 {n}", n))
    return out


def work_of(key, take):
    data = read(key)
    if not 1 <= (take or 0) <= len(data["takes"]):
        raise ValueError("请先选一个初版。")
    return data, folder(key) / f"take{take}"


def look(key, take, room, tell):
    """Is every line sung, once? Kept with the draft."""
    data, work = work_of(key, take)
    resing.ready()
    return score_fix.look(folder(key) / data["takes"][take - 1]["file"], data["lyrics"], data["bpm"], work, folder(key) / "log.txt", room, tell)


def seen(key, take):
    try:
        return json.loads((folder(key) / f"take{take}/look.json").read_text(encoding="utf-8"))
    except OSError:
        return None


def checks(key):
    """What was found in each draft, one row for each."""
    rows = []
    for name, n in named(key):
        found = seen(key, n)
        rows.append(f"- **{name}**：" + ("还没检查" if not found else ("✅ " if found["ok"] else "⚠️ ") + score_fix.tellings(found)))
    return "\n".join(rows)


def mend(key, take, paint, room, tell):
    """Sing again only the stretches of a draft that are not right. The results are new drafts; returns (numbers, texts still missing)."""
    found = look(key, take, room, tell)
    if found["ok"]:
        raise ValueError("这个初版每一句都唱到了，不用修补，可以直接锁谱。")
    data, work = work_of(key, take)
    songs, left = score_fix.mend(folder(key) / data["takes"][take - 1]["file"], data["lyrics"], found, paint, work, folder(key) / "log.txt", room, tell)
    made = []
    for x in songs:
        path = work / "mended.mp3"
        score_fix.store(x, path)
        n = keep_take(key, dict(path=path), mends=data["takes"][take - 1].get("mends") or take)
        made.append(n)
        try:
            look(key, n, room, lambda s: tell(f"最后核对修补的第 {len(made)} 个：{s}"))
        except ValueError as exc:  # the song is kept; it is looked at again before it can be locked
            tell(f"第 {len(made)} 个没核对完：{exc}")
    return made, left


def takes(key):
    return [str(folder(key) / t["file"]) for t in read(key)["takes"]] if key else []


def tonic(key):
    """Semitones above C of the 1 of a key; a minor key is written from its relative major."""
    name, mode = key.split()
    return (TONICS.index(name) + (3 if mode == "minor" else 0)) % 12


def lock(key, take, voice, name, sample, middle, room, tell, fill=False):
    """Turn a draft into a score with the voice singing it. A book that is there already is put aside, not lost."""
    resing.ready()
    data, work = work_of(key, take)
    home = folder(key)
    log = home / "log.txt"
    found = look(key, take, room, tell)
    if not found["ok"] and not fill:
        raise ValueError(f"这个初版还没唱全，先不锁谱：{score_fix.tellings(found)}。请点「自动修补」，或者换一个初版。")
    tell("准备这个人声的参考句")
    phrase = direct.prompt(voice, sample, log).resolve()
    tell("分开人声和伴奏")
    with room():
        vocals, backing = resing.stems((home / data["takes"][take - 1]["file"]).resolve(), work.resolve())
    tell("听出每个字的音高和时间")
    line = work.resolve() / "line.json"  # made while looking for lost lines
    if not line.exists():
        line = resing.timeline(vocals, resing.tidy(data["lyrics"]), work.resolve(), log, "guide_timeline")
    tell("排成简谱，补上漏唱的句子")
    work.mkdir(exist_ok=True)
    (work / "lyrics.txt").write_text(data["lyrics"], encoding="utf-8")
    resing.call("score_draft", line, work / "lyrics.txt", vocals, backing, work / "draft.json", "--bpm", data["bpm"], "--key", tonic(data["key"]),
                "--middle", middle or 0, log=log)
    fresh = home / f"new-{uuid4().hex}"
    try:
        run(fresh, "write", work / "draft.json", vocals, backing, phrase, log=log, room=room, tell=tell)
        if (home / "book").exists():
            (home / "book").rename(home / f"book-{time.strftime('%m%d%H%M%S')}")
        fresh.rename(home / "book")
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
    save(key, read(key) | dict(chosen=take, voice=voice, voice_name=name))


def run(book, do, *args, log, room, tell):
    tell("用所选人声照谱唱")
    with room():
        resing.call("score_book", do, book, *args, log=log, gpu=True, tell=lambda n: tell(f"用所选人声照谱唱 {n}"))


def book(key):
    if not locked(key):
        raise ValueError("请先选一个初版并锁定谱子。")
    return folder(key) / "book"


def version(key, n=None):
    b = book(key)
    n = int((b / "head").read_text()) if n is None else int(n)
    try:
        return json.loads((b / f"v{n}.json").read_text(encoding="utf-8"))
    except OSError:
        raise ValueError("没有这个版本。") from None


def versions(key):
    """[(label, number)], newest first."""
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in book(key).glob("v*.json")]
    return [(f"版本 {v['version']}　{v['change']}", v["version"]) for v in sorted(rows, key=lambda v: -v["version"])]


def audio(key, n=None):
    return str(book(key) / f"v{version(key, n)['version']}.mp3")


def back(key, n):
    v = version(key, n)
    (book(key) / "head").write_text(str(v["version"]))
    return v


def change(key, line, words, notes, beats, move, room, tell):
    words = re.sub(r"[^一-鿿A-Za-z0-9]", "", words or "")
    run(book(key), "line", int(line), f"--words={words}", f"--notes={(notes or '').strip()}", f"--beats={(beats or '').strip()}", f"--move={move or 0}",
        log=folder(key) / "log.txt", room=room, tell=tell)
    return version(key)


def again(key, line, room, tell):
    run(book(key), "again", int(line), log=folder(key) / "log.txt", room=room, tell=tell)
    return version(key)


def revoice(key, voice, name, sample, middle, room, tell):
    tell("准备这个人声的参考句")
    phrase = direct.prompt(voice, sample, folder(key) / "log.txt").resolve()
    run(book(key), "voice", phrase, "--middle", middle or 0, "--name", name, log=folder(key) / "log.txt", room=room, tell=tell)
    v = version(key)
    save(key, read(key) | dict(voice=voice, voice_name=name))
    return v


def publish(key):
    """The current version as a new song in the library."""
    data, v = read(key), version(key)
    dst = LIBRARY_DIR / f"{data['title']}-{time.strftime('%m%d-%H%M%S')}-我的声音.mp3"
    stamp = lambda t: f"[{int(t // 60):02d}:{t % 60:05.2f}]"
    source = Path(audio(key))
    records.publish(source, dst, title=data["title"], kind="我的声音", caption=data["caption"], bpm=v["bpm"], keyscale=f"{v['key']} major", language="zh",
                    lyrics="\n".join(x["text"] for x in v["lines"]), voice_name=data.get("voice_name"), voice_id=data.get("voice"), score=key, score_version=v["version"])
    records.save_lrc(dst, "\n".join(stamp(x["start"]) + x["text"] for x in v["lines"]))
    return dst


CSS = """
#score-how{padding:10px 14px 4px}#score-result{padding:4px 14px}#score-sheet{padding:0 10px}
#score-sheet .ln{display:flex;flex-wrap:wrap;align-items:flex-end;gap:2px 0;padding:7px 8px;border-bottom:1px solid var(--border-color-primary)}
#score-sheet .ln.now{background:var(--background-fill-secondary);outline:2px solid var(--color-accent)}
#score-sheet .no{width:7.5em;font-size:.8em;opacity:.75}#score-sheet .c{min-width:2.3em;padding:0 3px;text-align:center;line-height:1.35}
#score-sheet .c b{display:block;font-weight:600;font-variant-numeric:tabular-nums}#score-sheet .c i{display:block;font-style:normal;font-size:1.15em}
#score-sheet .c small{display:block;opacity:.65}#score-sheet .src{flex-basis:100%;font-size:.8em;opacity:.85;padding-left:9.4em}
"""


def show(v, changed=None):
    """The score as HTML: numbers over characters over beats."""
    if not v:
        return ""
    out = [f"<p>1={v['key']}　4/4　{v['bpm']:g} BPM　·　{html.escape(v['change'])}</p>"]
    for n, x in enumerate(v["sheet"], 1):
        words, boxes = iter(x["words"]), []
        for note, beat in zip(x["notes"].split(), x["beats"].split()):
            boxes.append(f"<span class=c><b>{html.escape(note)}</b><i>{'·' if note == '0' else next(words, '')}</i><small>{beat}</small></span>")
        said = [x["source"]] if x["source"] else []
        if v["tune"][n - 1] < .8:
            said.append(f"音准 {v['tune'][n - 1]:.0%}，请重点听")
        t = v["lines"][n - 1]["start"]
        out.append(f"<div class='ln{' now' if n == changed else ''}'><span class=no>第 {n} 句　{int(t // 60)}:{int(t % 60):02d}<br>"
                   f"{x['bar']} 小节 {x['beat']:g} 拍　{' '.join(x['chords'])}</span>{''.join(boxes)}"
                   + (f"<span class=src>{html.escape('；'.join(said))}</span>" if said else "") + "</div>")
    if v.get("left"):
        out.append(f"<p>没有位置放下的句子：{html.escape('、'.join(v['left']))}</p>")
    return "".join(out)


def report(v):
    """What a change did, in one or two sentences."""
    text = f"✅ 版本 {v['version']}：{v['change']}。唱了 {len(v['sung'])} 句，用时 {v['took']:.0f} 秒。" if v.get("took") else f"版本 {v['version']}：{v['change']}。"
    if v.get("differs") and len(v["sung"]) < len(v["lines"]):
        a, b = v["differs"]
        text += f"只有 {a:.1f}–{b:.1f} 秒和上一版不同，其余完全没变。"
    low = [str(i) for i in v.get("sung", []) if v["tune"][i - 1] < .8]
    if low:
        text += f"第 {'、'.join(low)} 句音准不到 80%，请重点听。"
    return text + "".join(f"\n\n⚠️ {w}。" for w in v.get("warn", []))
