"""The page「谱子写歌」: paste words, choose a first draft, lock its score, change one line at a time."""
import time

import gradio as gr

from . import deepseek, jobs, ollama, score, score_fix, voice, voice_style
from .util import with_ticker

NO = gr.skip()
DRAFTS, SHOWN = 3, 9  # first drafts of a song; players on the page


def ask(lock):
    """The writer that is chosen on the first page, as ask(system, user)."""
    if deepseek.chosen():
        return deepseek.chat
    st = ollama.status()
    if not st["up"] or not st["model"]:
        raise ValueError(st["message"])

    def local(system, user):
        with lock():
            return ollama.chat(system, user, st["model"])
    return local


def build(engine, lock, room, guarded, voices, refresh, refreshed):
    """engine: composes; room: the graphics card for a tool; voices(): entries of the voice list; refresh: of the library."""

    def fail(exc):
        return gr.Error(str(exc), duration=None)

    def singer(key):
        try:
            who, name, sample = voice.select(key)
        except ValueError as exc:
            raise fail(exc) from None
        try:
            record = voice_style.ensure(who, engine, lock)
        except Exception as exc:  # only the usual pitch is needed here; without it the melody stays where it is
            print("没能分析这个人声的音域：", exc, flush=True)
            record = voice_style.read(who) or {}
        return who, name, sample, (record.get("range") or [0, 0, 0])[1]

    def ticking(work, title, seconds):
        """Progress texts, then what work(tell) returns."""
        now, began = [""], time.time()
        try:
            for x in with_ticker(lambda: (work(lambda s: now.__setitem__(0, s)),), title, seconds, began):
                yield f"⏳ {x}　{now[0]}" if isinstance(x, str) else x
        except (ValueError, OSError, RuntimeError) as exc:
            raise fail(exc) from None

    def write(text):
        for x in ticking(lambda tell: score.describe(text, ask(lock)), "正在写描述", 40 if not deepseek.chosen() else 6):
            if isinstance(x, str):
                yield *[NO] * 6, x
            else:
                d = x[0]
                yield d["title"], d["lyrics"], d["caption"], d["bpm"], d["key"], d["seconds"], "描述写好了，可以改。歌词一个字没动，只加了换行和分段标记。"

    def players(key):
        have = list(zip(score.takes(key), score.named(key)))
        new = have[DRAFTS:][-(SHOWN - DRAFTS):]  # the drafts, then the newest mended ones
        have = have[:DRAFTS] + new
        return [gr.update(value=have[i][0], label=have[i][1][0], visible=True) if i < len(have) else gr.update(value=None, visible=False) for i in range(SHOWN)]

    def picks(key, prefer=None):
        rows = score.named(key)
        rows = rows[:DRAFTS] + rows[DRAFTS:][-(SHOWN - DRAFTS):]
        wish = prefer or (score.read(key).get("chosen") if key else None)
        return gr.update(choices=rows, value=wish if wish in [n for _, n in rows] else rows[0][1] if len(rows) == 1 else None)

    def draft(title, text, caption, bpm, key, seconds, count):
        try:
            ident = score.new(title, text, caption, bpm, key, seconds)
        except ValueError as exc:
            raise fail(exc) from None
        data = score.read(ident)

        def one(tell):
            made = engine.generate(data["caption"], data["lyrics"], data["bpm"], data["seconds"], "zh", reference_opts=score.options(data))
            score.keep_take(ident, made)
        for n in range(1, int(count) + 1):
            for x in ticking(one, f"正在作第 {n}/{int(count)} 个初版", 40):
                if isinstance(x, str):
                    yield *[NO] * (SHOWN + 3), x
            yield gr.update(choices=score.songs(), value=ident), *players(ident), picks(ident), score.checks(ident), f"初版 {n} 可以听了。" + (
                "下一个正在做。" if n < count else "正在逐句检查有没有漏唱，可以先听。")
            jobs.checkpoint()
        for n in range(1, int(count) + 1):
            for x in ticking(lambda tell: score.look(ident, n, room, tell), f"正在检查第 {n}/{int(count)} 个初版", 35):
                if isinstance(x, str):
                    yield *[NO] * (SHOWN + 3), x
            yield *[NO] * (SHOWN + 2), score.checks(ident), "检查完了。请选一个曲子；没唱全的先点「自动修补」，只重做有问题的那一段。只听旋律和伴奏，嗓子后面会换。"

    def paint(ident):
        """Lets the composer sing one stretch of a song again; the words are those of the whole song."""
        data = score.read(ident)

        def run(wav, a, b):
            more = dict(task_type="repaint", chunk_mask_mode="explicit", thinking=False, src_audio=str(wav), repainting_start=round(a, 2), repainting_end=round(b, 2))
            return engine.generate(data["caption"], score.layout(score.lines_of(data["lyrics"])), data["bpm"], round(score_fix.sf.info(str(wav)).duration, 2), "zh",
                                   reference_opts=score.options(data) | more)["path"]
        return run

    def mend(ident, take):
        if not ident:
            raise fail("请先出初版。")
        for x in ticking(lambda tell: score.mend(ident, take, paint(ident), room, tell), "正在修补没唱全的地方", 200):
            if isinstance(x, str):
                yield *[NO] * (SHOWN + 2), x
            else:
                made, left = x[0]
                good = [n for n in made if (score.seen(ident, n) or {}).get("ok")]
                yield *players(ident), picks(ident, (good or made)[0]), score.checks(ident), (
                    f"✅ 修好了 {len(good)} 个，请听一听，挑一个再锁谱。没问题的地方和原来一样。" if good else
                    "⚠️ 重做了几轮，还没有全部唱好" + (f"：{'、'.join(left)}" if left else "") + "。建议换一个初版。")

    def view(ident, line=None, message=""):
        """Everything that shows the current version."""
        if not ident or not score.locked(ident):
            return gr.update(visible=False), None, "", gr.update(choices=[], value=None), gr.update(choices=[], value=None), "", "", "", 0, message
        v = score.version(ident)
        line = line if line and line <= len(v["sheet"]) else 1
        rows = [(f"{n}. {x['words']}", n) for n, x in enumerate(v["sheet"], 1)]
        x = v["sheet"][line - 1]
        return (gr.update(visible=True), score.audio(ident), score.show(v, line), gr.update(choices=score.versions(ident), value=v["version"]),
                gr.update(choices=rows, value=line), x["words"], x["notes"], x["beats"], 0, message)

    def opened(ident):
        if not ident:
            return *[NO] * 6, *players(None), picks(None), "", NO, *view(None)
        d = score.read(ident)
        return (d["title"], d["lyrics"], d["caption"], d["bpm"], d["key"], d["seconds"], *players(ident), picks(ident), score.checks(ident),
                d.get("voice") or NO, *view(ident))

    def lock_it(ident, take, who, fill):
        if not ident:
            raise fail("请先出初版。")
        if not who:
            raise fail("请选一个人声来唱。")

        def work(tell):
            tell("准备人声")
            score.lock(ident, take, *singer(who), room, tell, fill)
        for x in ticking(work, "正在锁定谱子并演唱", 200):
            if isinstance(x, str):
                yield *[NO] * 9, x
        v = score.version(ident)
        filled = sum(x["source"].startswith("补的") for x in v["sheet"])
        yield view(ident, 1, f"✅ 谱子锁定了，共 {len(v['sheet'])} 句" + (f"，其中 {filled} 句是补的，已在谱上标明来历" if filled else "") +
                   f"。用时 {v['took']:.0f} 秒唱完。以后每次修改只重唱改动的那一句，伴奏不动。")

    def step(work, title, seconds, ident, line):
        if not ident:
            raise fail("请先选一首歌。")
        for x in ticking(work, title, seconds):
            if isinstance(x, str):
                yield *[NO] * 9, x
            else:
                yield view(ident, line, score.report(x[0]))

    def change(ident, line, words, notes, beats, move):
        yield from step(lambda tell: score.change(ident, line, words, notes, beats, move, room, tell), "正在重唱这一句", 18, ident, line)

    def again(ident, line):
        yield from step(lambda tell: score.again(ident, line, room, tell), "正在重唱这一句", 18, ident, line)

    def revoice(ident, line, who):
        if not who:
            raise fail("请选一个人声。")
        yield from step(lambda tell: score.revoice(ident, *singer(who), room, tell), "正在换人声重唱全曲", 110, ident, line)

    def pick_line(ident, line):
        if not ident or not line:
            return NO, NO, NO, NO, NO
        v = score.version(ident)
        x = v["sheet"][line - 1]
        return score.show(v, line), x["words"], x["notes"], x["beats"], 0

    def go_back(ident, n, line):
        if not ident or n is None:
            return view(ident)
        try:
            return view(ident, line, score.report(score.back(ident, n)) + "现在在这个版本上，接着改会生成新版本。")
        except ValueError as exc:
            raise fail(exc) from None

    def publish(ident):
        try:
            return f"✅ 已存进作品库：{score.publish(ident).stem}"
        except (ValueError, OSError) as exc:
            raise fail(exc) from None

    gr.Markdown("先让 AI 出几个初版，程序逐句检查有没有漏唱，没唱全的只重做那一段。唱全了，你选定曲子，再把谱子和伴奏锁住。以后改词、改音、改长短都在谱子上做，只重唱那一句，其他地方不变。目前只支持中文歌词。")
    with gr.Row():
        songs = gr.Dropdown(label="打开做过的歌", choices=score.songs(), value=None, elem_id="score-song", scale=4)
        fresh = gr.Button("写一首新的", scale=0, min_width=130)
    with gr.Accordion("第一步：贴歌词，出初版", open=True):
        words = gr.Textbox(label="歌词（一字不改；标点处会自动换行）", lines=10, max_lines=24, elem_id="score-words")
        ask_btn = gr.Button("自动写描述和分段", elem_id="score-describe")
        caption = gr.Textbox(label="给作曲模型的描述（英文效果好，原样使用）", lines=4, max_lines=8, elem_id="score-caption")
        with gr.Row():
            title = gr.Textbox(label="歌名", max_lines=1)
            bpm = gr.Slider(50, 140, value=72, step=1, label="速度 BPM")
            key = gr.Dropdown(score.KEYS, value="C major", label="调")
        with gr.Row():
            seconds = gr.Slider(60, 300, value=150, step=5, label="长度（秒）")
            count = gr.Slider(1, DRAFTS, value=DRAFTS, step=1, label="初版个数（每个约 40 秒）")
        with gr.Row():
            draft_btn = gr.Button("出初版", variant="primary", elem_id="score-draft")
            stop = gr.Button("取消", variant="stop")
        status = gr.Markdown(elem_id="score-status")
    with gr.Accordion("第二步：选一个初版，锁定谱子", open=True):
        audios = [gr.Audio(label=f"初版 {i}", type="filepath", interactive=False, visible=False) for i in range(1, SHOWN + 1)]
        found = gr.Markdown(elem_id="score-found")
        with gr.Row():
            take = gr.Radio(label="用哪个曲子", choices=[], elem_id="score-take")
            who = gr.Dropdown(label="谁来唱", choices=voices(), value=None, elem_id="score-voice")
        with gr.Row():
            mend_btn = gr.Button("自动修补没唱全的地方", elem_id="score-mend")
            lock_btn = gr.Button("锁定谱子并演唱（约 3 分钟）", variant="primary", elem_id="score-lock")
            stop2 = gr.Button("取消", variant="stop")
        with gr.Accordion("更多", open=False):
            fill = gr.Checkbox(label="没唱全也锁谱：漏的句子借别的句子的旋律补上（通常不好听）", value=False, elem_id="score-fill")
        note = gr.Markdown(elem_id="score-note")
    with gr.Group(visible=False) as desk:
        now = gr.Audio(label="当前版本", type="filepath", interactive=False, elem_id="score-audio")
        with gr.Row():
            history = gr.Dropdown(label="版本记录（选一个就退回到那一版）", choices=[], scale=4, elem_id="score-history")
            keep = gr.Button("存进作品库", scale=0, min_width=130, elem_id="score-keep")
        gr.Markdown("### 改一句\n音：1 到 7，低八度写 `5.`，高八度写 `1'`，一个字唱几个音用 `2-3`，停顿写 `0`。拍：每组音对应一个拍数，`0.25` 是四分之一拍。", elem_id="score-how")
        with gr.Row():
            line = gr.Dropdown(label="第几句", choices=[], elem_id="score-line")
            new_words = gr.Textbox(label="词", max_lines=1, elem_id="score-line-words")
        with gr.Row():
            notes = gr.Textbox(label="音", max_lines=1, elem_id="score-line-notes")
            beats = gr.Textbox(label="拍", max_lines=1, elem_id="score-line-beats")
            move = gr.Number(label="整句移动（拍，负数是提前）", value=0, step=.25)
        with gr.Row():
            change_btn = gr.Button("只重唱这一句", variant="primary", elem_id="score-change")
            again_btn = gr.Button("谱子不变，再唱一次")
            voice_btn = gr.Button("全曲换成上面选的人声")
            stop3 = gr.Button("取消", variant="stop")
        result = gr.Markdown(elem_id="score-result")
        sheet = gr.HTML(elem_id="score-sheet")
    screen = [desk, now, sheet, history, line, new_words, notes, beats, move]
    form = [title, words, caption, bpm, key, seconds]
    at_once = dict(concurrency_limit=None, trigger_mode="multiple", show_progress="hidden")
    quiet = dict(show_progress="hidden", api_visibility="private")
    ask_btn.click(guarded(write, "写描述", 7), words, [*form, status], api_name="score_describe", **at_once)
    draft_btn.click(guarded(draft, "出初版", SHOWN + 4), [*form, count], [songs, *audios, take, found, status], api_name="score_draft", **at_once)
    mend_btn.click(guarded(mend, "修补初版", SHOWN + 3), [songs, take], [*audios, take, found, note], api_name="score_mend", **at_once)
    songs.input(opened, songs, [*form, *audios, take, found, who, *screen, result], **quiet)
    fresh.click(lambda: (None, "", "", "", 72, "C major", 150, *players(None), picks(None), "", NO, *view(None)), None,
                [songs, *form, *audios, take, found, who, *screen, result], **quiet)
    lock_btn.click(guarded(lock_it, "锁定谱子", 10), [songs, take, who, fill], [*screen, note], api_name="score_lock", **at_once)
    change_btn.click(guarded(change, "改一句", 10), [songs, line, new_words, notes, beats, move], [*screen, result], api_name="score_change", **at_once)
    again_btn.click(guarded(again, "重唱一句", 10), [songs, line], [*screen, result], **at_once)
    voice_btn.click(guarded(revoice, "换人声", 10), [songs, line, who], [*screen, result], **at_once)
    line.input(pick_line, [songs, line], [sheet, new_words, notes, beats, move], **quiet)
    history.input(go_back, [songs, history, line], [*screen, result], **quiet)
    keep.click(publish, songs, result, **quiet).success(refresh, None, refreshed)
    for b in (stop, stop2, stop3):
        b.click(lambda: gr.Info(jobs.cancel()), None, None, queue=False, show_progress="hidden")
    return songs, who
