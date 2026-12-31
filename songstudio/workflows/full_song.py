"""做一首完整的歌：作曲演唱，按需要换成所选声音或沿用原曲伴奏，最后存进作品库。

run(request, studio) 是生成器：先给出若干 Progress，最后给出一个 SongResult。做不下去时抛 WorkflowError。
"""
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .. import design, direct, jobs, library, phrasing, records, reference as songref, revisions, stems, voice, voice_style
from ..config import LIBRARY_DIR, OUT_DIR
from ..util import clean_title, with_ticker
from .singing import in_style, pick_voice, sung_by
from .studio import Progress, WorkflowError

NOT_SINGING = ("混音", "伴奏", "清唱")


@dataclass(frozen=True)
class SongRequest:
    lyrics: str
    caption: str = ""                 # 风格描述，写给作曲模型
    bpm: float | None = None
    seconds: float = 180
    language: str = "zh"
    title: str = ""
    prompt: str = ""                  # 用户原来那句话，只存进记录
    wish: str | None = None           # 判断声音和风格合不合时看的文字；不填就看 caption
    seed: int | None = None
    # 声音
    use_voice: bool = False
    voice_id: str | None = None       # 不填就用当前声音
    shift: int = 0                    # 半音
    manner: str = voice_style.OFF
    denoise: bool = False
    polish: bool = False
    # 预设
    singer_design: str | None = None
    beat_design: str | None = None
    # 参考曲
    reference_id: str | None = None
    follow: bool = False
    strength: float = 1.0
    keep_backing: bool = False
    alignment: float = 0.0
    # 给作品库里的一首歌做新版本
    target: tuple | None = field(default=None, repr=False)


@dataclass(frozen=True)
class SongResult:
    title: str
    seed: int
    bpm: float | None
    message: str
    audio: str | None = None          # 不换声的成品；换声时是换声前的原唱（如果留了）
    voiced: str | None = None         # 换成所选声音的成品
    saved: tuple[str, ...] = ()       # 作品库里新增的文件


def _letters(text):
    return re.sub(r"\[.*?\]|[\W_]", "", text or "").casefold()


def _check(req, kind):
    """不占显卡就能看出来的问题。kind 是要改的那首歌的版本。返回是否锁定原唱咬字。"""
    if not (req.lyrics or "").strip():
        raise WorkflowError("请先填写歌词。")
    if req.keep_backing and not req.follow:
        raise WorkflowError("保留原伴奏需要先开启「完整版跟随原曲节奏与结构」。")
    if req.follow and not req.reference_id:
        raise WorkflowError("请先选择参考曲。")
    if req.keep_backing and req.use_voice and req.shift:
        raise WorkflowError("保留原伴奏时请将换声音高设为 0，避免原伴奏变调。")
    if req.keep_backing and kind in NOT_SINGING:
        raise WorkflowError("请使用原唱版本，或退出修改后再保留原伴奏。")
    strict = bool(req.reference_id and req.follow and req.alignment == 1)
    if strict:
        expected = _letters(songref.read(req.reference_id)["ace"].get("lyrics"))
        if not expected or _letters(req.lyrics) != expected:
            raise WorkflowError("1.00 锁定原唱咬字，仅适用于原词。改词重唱请将唱词对齐度降至 0.99 或以下。")
        if req.use_voice and req.shift:
            raise WorkflowError("锁定原唱咬字时请将音高调整为 0。")
        if kind in NOT_SINGING:
            raise WorkflowError("逐字锁定请退出修改后生成，避免旧混音的变速设置影响同步。")
    return strict


def _wait(work, text, seconds, t0, original=None):
    """运行 work()，期间给出进度；它的结果用 return 交回（配合 yield from）。"""
    done = None
    for x in with_ticker(work, text, seconds, t0):
        if isinstance(x, str):
            yield Progress(x, original=original)
        else:
            done = x
    return done


def _keep(target, audio, dst, source=None, **fields):
    """存进作品库：有 target 就作为它的新版本，否则存成 dst。返回 (歌名, 新增的文件)。"""
    jobs.saving()
    if target:
        before = set(library.files())
        title = revisions.publish_version(target, audio, source, **fields)
        return title, tuple(str(p) for p in library.files() if p not in before)
    records.publish(audio, dst, source, **fields)
    return None, (str(dst),)


def run(req, studio, note=""):
    """note：前面写词时要告诉用户的话，会放在进度和结果里。"""
    t0 = time.time()
    version, dest, target = {"title": "", "kind": None}, None, req.target
    if target:
        dest = revisions.resolve(target)
        version = library.parse(dest.stem)
        if req.use_voice or version["kind"] == "我的声音":
            version["kind"] = "我的声音" if req.use_voice else None
    kind = version["kind"]
    if req.use_voice:
        vid, vname, sample = pick_voice(req.voice_id)
    strict = _check(req, kind)
    if not studio.engine:
        raise WorkflowError("请启动完整版音乐引擎。")
    ref, follow, lyrics, seconds, lang = req.reference_id, req.follow, req.lyrics, req.seconds, req.language
    caption, bpm, about = design.apply(voice_style.split(req.caption)[0], req.bpm, req.singer_design, req.beat_design)
    if ref:
        about.update(reference_id=ref, follow_rhythm=follow)
    opts = songref.options(ref, bpm, seconds, follow, req.strength)
    if req.use_voice and not (ref and follow):
        caption, bpm, more, told = in_style(studio, vid, caption, bpm, req.caption if req.wish is None else req.wish, req.manner, ref)
        opts, note = more | opts, f"{note} {told}。" if told else note
        about.update(voice_style=req.manner)
    original_audio = None
    if ref and follow:
        about.update(follow_strength=req.strength, keep_backing=req.keep_backing, lyric_alignment=req.alignment)
        if req.keep_backing or req.alignment:
            original_audio = songref.source(ref)
            if req.alignment:
                opts["_alignment_source"] = original_audio
    title = version["title"] if target else clean_title(req.title) or "未命名"
    about.update(title=title, prompt=req.prompt)

    if req.use_voice and not follow and studio.singer.usable(lyrics):
        yield from _from_score(req, studio, note, t0, caption, bpm, opts, about, (vid, vname, sample))
        return

    step = "第 1/2 步：" if req.use_voice else ""
    seed_note = f"（种子 {req.seed}）" if req.seed is not None else ""
    yield Progress(f"{note} ⏳ {step}开始作曲{seed_note}…", bpm=bpm, started=True)
    made = yield from _wait(lambda: studio.engine.generate(caption, lyrics, bpm, seconds, lang, seed=req.seed, reference_opts=opts),
                            f"⏳ {step}AI 正在作曲和演唱{seed_note}…", 8 + float(seconds) * 0.3, t0)
    stamp = f"{datetime.now():%m%d-%H%M%S}"
    song, seed, extra = made["path"], made["seed"], ""
    if original_audio:
        def rematch():
            with studio.alone():
                return phrasing.render(original_audio, made["path"], req.alignment, req.keep_backing, made.get("reference_lrc", ""),
                                       sample if strict and req.use_voice else None)
        song, info = yield from _wait(rematch, "分离原唱与新唱，处理节奏和伴奏…", 60, t0)
        if strict:
            extra = " 已保留原唱逐字时序，使用参考音色调整频谱。"
        elif info:
            extra = f" 已匹配 {info['matched']}/{info['total']} 句起音，未匹配句请试听核对。"
        if req.keep_backing:
            extra += " 已使用原曲分离伴奏。"
    records.write(song, dict(records.read(song), **about))

    if strict and req.use_voice:
        new, saved = _keep(target, song, LIBRARY_DIR / f"{title}-{stamp}-我的声音.mp3", kind="我的声音", voice_id=vid, voice_name=vname, shift=0)
        title = new or title
        yield SongResult(title, seed, bpm, f"《{title}》已保存。{extra}", voiced=song, saved=saved)
        return

    if target:
        def render_version():
            if not kind:
                return song, {}
            out = OUT_DIR / f"{uuid4().hex}.mp3"
            with studio.alone():
                if req.use_voice:
                    if voice.clone(song, out, req.shift, sample).returncode:
                        raise WorkflowError("换声失败，原曲已保留。")
                    return str(out), dict(shift=req.shift, voice_id=vid, voice_name=vname)
                old = records.read(dest)
                settings = {k: old[k] for k in ("volumes", "mutes", "solos", "pitch", "tempo")}
                key = Path(song).stem
                try:
                    stems.split(key, source=song)
                    stems.mix(key, settings["volumes"], settings["mutes"], settings["solos"], out, settings["tempo"], settings["pitch"])
                    return str(out), settings
                finally:
                    library.clear_cache(Path(song))
        final, options = yield from _wait(render_version, "正在生成所选版本…", 40, t0)
        new, saved = _keep(target, final, None, song if final != song else None, kind=kind, **options)
        yield SongResult(new, seed, bpm, f"已生成《{new}》，原曲已保留。{extra}", audio=None if req.use_voice else final,
                         voiced=final if req.use_voice else None, saved=saved)
        return

    original = LIBRARY_DIR / f"{title}-{stamp}.mp3"
    t1 = time.time() - t0
    if not req.use_voice:
        _, saved = _keep(None, song, original)
        yield SongResult(title, seed, bpm, f"✅ 《{title}》完成，用时 {t1:.0f} 秒，已存进作品库。{extra}", audio=song, saved=saved)
        return

    mine = OUT_DIR / f"{title}-{stamp}-我的声音.mp3"

    def convert():
        with studio.alone():
            return voice.clone(song, mine, req.shift, sample)
    done = yield from _wait(convert, f"✅ 原唱好了（{t1:.0f} 秒），可以先听。⏳ 第 2/2 步：换成你的声音…", 15 + float(seconds) * 0.25, t0, original=song)
    if done.returncode or not mine.exists():
        raise WorkflowError("换声音失败：" + (done.stdout + done.stderr)[-400:])
    _, first = _keep(None, song, original)
    _, second = _keep(None, mine, LIBRARY_DIR / mine.name, original, kind="我的声音", shift=req.shift, voice_id=vid, voice_name=vname)
    yield SongResult(title, seed, bpm, f"✅ 《{title}》全部完成，用时 {time.time() - t0:.0f} 秒。两个版本都已存进作品库。{extra}",
                     audio=song, voiced=str(mine), saved=first + second)


def _from_score(req, studio, note, t0, caption, bpm, opts, about, who):
    """中文歌词：所选声音照着谱子唱，不经过换声。"""
    vid, vname, sample = who
    make = lambda n: studio.engine.generate(caption, req.lyrics, bpm, req.seconds, req.language, reference_opts=opts)
    res = None
    for x in sung_by(studio, make, req.lyrics, caption, bpm, req.language, vid, vname, sample, direct.FULL_TAKES, req.denoise, req.polish, t0):
        if isinstance(x, str):
            yield Progress(x)
        else:
            res = x
    title = about["title"]
    mine = OUT_DIR / f"{title}-{datetime.now():%m%d-%H%M%S}-我的声音.mp3"
    shutil.move(res["path"], mine)
    records.write(mine, dict(records.read(res["guide"]), sung="score", **about))
    new, saved = _keep(req.target, mine, LIBRARY_DIR / mine.name, kind="我的声音", shift=0, voice_id=vid, voice_name=vname)
    title = new or title
    told = f" {res['note']}。" if res["note"] else ""
    yield SongResult(title, res["seed"], bpm, f"✅ 《{title}》完成，用「{vname}」照谱唱，用时 {time.time() - t0:.0f} 秒，已存进作品库。{note}{told}",
                     voiced=str(mine), saved=saved)
