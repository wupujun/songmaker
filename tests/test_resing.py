import contextlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from songstudio import jobs, resing


def song(problems=(), **more):
    line = lambda text, t: dict(text=text, start=t, end=t + 2, chars=[
        dict(text=c, start=t + i, end=t + i + 1, notes=[dict(start=t + i, end=t + i + 1, midi=60 + i)]) for i, c in enumerate(text)])
    return dict(passed=not problems, problems=list(problems), kept=[], dropped=[], lines=[line("春风", 61.), line("秋月", 65.)], **more)


from songstudio import deepseek as _online
from pathlib import Path as _Path
_online.FOLDER = _Path(__file__).with_name("no-settings")  # tests never use the key or the choice of the user


class ResingTests(unittest.TestCase):
    def test_tidy_drops_decoration(self):
        self.assertEqual(resing.tidy("啦~啦~啦\n望著　你 ^_^\n[Chorus]\n"), "啦啦啦\n望着 你\n[Chorus]")

    def test_vocables_and_tags_survive_rewrite(self):
        text = "春风 吹\n啦啦啦\n[原声]\n好啦"
        out = resing.new_words(text, "", write=lambda t, theme: resing.rewrite.rewrite(t, theme, self.ask))
        self.assertEqual(out.splitlines()[1:3], ["啦啦啦", "[原声]"])
        self.assertTrue(resing.rewrite.same_layout(text, out))

    @staticmethod
    def ask(system, body, **_):
        return json.dumps({k: "新" * n for k, (s, n) in json.loads(body)["待写"].items()}, ensure_ascii=False)

    def test_notation(self):
        self.assertEqual([resing.degree(m) for m in (60, 61, 72, 59)], ["1", "#1", "1\u0307", "7\u0323"])
        self.assertEqual([resing.tonic(k) for k in ("G major", "A minor", "Bb major", "F# minor", "")], [7, 0, 10, 9, 0])

    def test_failure_names_the_line(self):
        bad = song([dict(line=1, kind="歌词不符", detail="")])
        text = resing.failure_text(bad)
        self.assertIn("第 2 句「秋月」（1:05）", text)
        self.assertNotIn("第 1 句", text)
        self.assertEqual(resing.sheet(bad).count("rs-bad"), 1)

    def test_sheet_escapes_lyrics(self):
        self.assertNotIn("<b>x", resing.sheet(song(), dict(lines=[dict(text="<b>x")] * 2)))

    def test_board_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            board = resing.Board(Path(d) / "last.json")
            self.assertEqual(board.steps(), "")
            board.begin("春天", resing.AUTO)
            board.go(1)
            board.go(4, sheet="<div>", vocals="v.mp3")
            board.show(detail="3/20")
            self.assertIn("4/5 用原唱音色重唱 · 第 3/20 段", board.steps())
            self.assertIn("第 4/5 步", board.steps())
            after = resing.Board(Path(d) / "last.json")
            self.assertEqual((after.now["status"], after.now["vocals"]), ("failed", "v.mp3"))
            self.assertIn("接着做", after.now["message"])
            self.assertIn("已停止", after.steps())

    def test_run_continues_where_it_broke_off(self):
        with tempfile.TemporaryDirectory() as d:
            d, ran, asked, broken = Path(d), [], [], [True]
            (d / "a.mp3").write_bytes(b"x")
            (d / "t.json").write_text(json.dumps(song()), encoding="utf-8")

            def call(script, *a, **k):
                ran.append(script)
                if script == "relyric":
                    a[2].write_text(json.dumps(song()), encoding="utf-8")
                if script == "render_score" and broken.pop() if broken else False:
                    raise ValueError("停")
                if script == "render_score":
                    (a[2] / "part1").mkdir(parents=True)
                if script == "check_song":
                    a[4].mkdir()
                    for name in ("mix.mp3", "clean.mp3"):
                        (a[4] / name).write_bytes(b"x")
                    (a[4] / "report.json").write_text('{"on_time":1,"in_tune":1,"moves":{},"off_beat":0}')

            def words(text, theme, song=None):
                asked.append(text)
                return "夏雨\n冬雪"
            with patch.multiple(resing, CACHE=d / "cache", OUT_DIR=d, REVIEW=0, CHECK=0, ready=lambda: None, stems=lambda s, f: (d / "v", d / "b"),
                                timeline=lambda *a: d / "t.json", call=call, new_words=words):
                with self.assertRaisesRegex(ValueError, "停"):
                    resing.produce(d / "a.mp3", "春风\n秋月")
                out = resing.produce(d / "a.mp3", "春风\n秋月")
            self.assertEqual((len(asked), out["words"], out["mix"].exists()), (1, "夏雨\n冬雪", True))
            self.assertEqual(list((d / "cache").glob("*/run-*")), [])

    def test_a_good_first_take_is_not_sung_again(self):
        def renders(passed, on_time=.97):
            with tempfile.TemporaryDirectory() as d:
                d, ran = Path(d), []
                (d / "a.mp3").write_bytes(b"x")
                (d / "t.json").write_text(json.dumps(song()), encoding="utf-8")

                def call(script, *a, **k):
                    ran.append(script)
                    if script == "render_score":
                        (a[2] / "part1").mkdir(parents=True, exist_ok=True)
                    if script == "check_song":
                        a[4].mkdir()
                        for name in ("mix.mp3", "clean.mp3"):
                            (a[4] / name).write_bytes(b"x")
                        (a[4] / "report.json").write_text(json.dumps(dict(on_time=on_time, in_tune=.99, moves={"0": .1}, off_beat=1)))
                    if script == "accept":
                        (a[2] / "faults.json").write_text(json.dumps(dict(passed=passed, faults=[], voices=[], share=0)))
                with patch.multiple(resing, CACHE=d / "cache", OUT_DIR=d, REVIEW=0, CHECK=0, ready=lambda: None, stems=lambda s, f: (d / "v", d / "b"),
                                    timeline=lambda *a: d / "t.json", call=call):
                    resing.produce(d / "a.mp3", "春风\n秋月", mode=resing.SAME)
                return ran.count("render_score"), ran.count("accept")
        self.assertEqual(renders(True), (1, 1))
        self.assertEqual(renders(False)[0], 3)
        self.assertEqual(renders(True, on_time=.95)[0], 3)

    def test_fit_counts_each_line_and_keeps_layout(self):
        old = "[Verse]\n春风 吹过\n啦啦啦\n秋月"
        self.assertEqual(resing.fit(old, "夏雨落下\n啦啦啦\n冬雪。"), ("[Verse]\n夏雨 落下\n啦啦啦\n冬雪", []))
        text, wrong = resing.fit(old, "夏雨落\n啦啦啦\n冬雪")
        self.assertEqual(len(wrong), 1)
        self.assertIn("第 1 句「夏雨落」：需要 4 个字，现在 3 个", wrong[0])
        self.assertIn("3 句", resing.fit(old, "夏雨落下")[1][0])
        self.assertIn("汉字", resing.fit("春风", "ab")[1][0])

    def review(self, act, seconds=.6):
        """Run a review in a thread, act on the board, return (result, seconds taken, draft exists)."""
        import threading
        with tempfile.TemporaryDirectory() as d, patch.object(resing, "REVIEW", seconds):
            board, draft, out = resing.Board(Path(d) / "last.json"), Path(d) / "draft.json", {}
            draft.write_text(json.dumps(dict(text="夏雨", touched=False)), encoding="utf-8")
            board.begin("歌", resing.AUTO)
            board.go(3)

            def run():
                try:
                    out["text"] = board.review("春风", draft)
                except jobs.Cancelled:
                    out["text"] = None
            t, thread = time.time(), threading.Thread(target=run)
            thread.start()
            while not board.now["wait"]:
                time.sleep(.01)
            act(board, thread)
            thread.join(5)
            return out["text"], time.time() - t, draft.exists()

    def test_untouched_words_go_on_after_the_countdown(self):
        text, took, _ = self.review(lambda b, t: self.assertIn("秒</b>后自动", b.waiting()))
        self.assertEqual(text, "夏雨")
        self.assertGreater(took, .5)

    def test_typing_stops_the_clock_until_confirmed(self):
        def act(board, thread):
            board.edit("new", "夏雨来")
            thread.join(1.2)
            self.assertTrue(thread.is_alive())
            self.assertIn("需要 2 个字，现在 3 个", board.waiting())
            self.assertTrue(board.confirm("new", "夏雨来"))
            thread.join(.5)
            self.assertTrue(thread.is_alive())
            board.edit("new", "冬雪")
            self.assertEqual(board.confirm("new", "冬雪"), [])
        self.assertEqual(self.review(act)[0], "冬雪")

    def test_cancel_while_waiting_drops_the_draft(self):
        with jobs.start("x") as job:
            text, _, kept = self.review(lambda b, t: job.cancelled.set(), 9)
        self.assertEqual((text, kept), (None, False))

    def test_pasted_words_are_aligned_again(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            d, seen, out = Path(d), [], {}
            (d / "a.mp3").write_bytes(b"x")
            (d / "t.json").write_text(json.dumps(song()), encoding="utf-8")
            board = resing.Board(d / "last.json")
            board.begin("歌", resing.AUTO)

            def timeline(vocals, words, *a):
                seen.append(words)
                return d / "t.json"

            def words(text, theme, song=None):
                raise ValueError("到写词为止")
            with patch.multiple(resing, CACHE=d / "cache", OUT_DIR=d, CHECK=.8, ready=lambda: None, new_words=words,
                                stems=lambda s, f: (d / "v", d / "b"), timeline=timeline, heard=lambda *a: None):
                def run():
                    try:
                        resing.produce(d / "a.mp3", "春天\n秋月", board=board, listen=contextlib.nullcontext)
                    except ValueError as exc:
                        out["exc"] = str(exc)
                thread = threading.Thread(target=run)
                thread.start()

                def until(ok):
                    t = time.time()
                    while not ok():
                        self.assertLess(time.time() - t, 5)
                        time.sleep(.01)
                until(lambda: board.now["wait"])
                self.assertIn("粘贴标准歌词", board.waiting("old"))
                self.assertEqual(board.waiting("new"), "")
                board.edit("new", "x")  # typing in the other box changes nothing
                self.assertFalse(board.now["wait"]["touched"])
                board.edit("old", "")
                thread.join(1.2)
                self.assertTrue(thread.is_alive())
                self.assertTrue(board.confirm("old", " "))
                board.edit("old", "春风\n秋月")
                self.assertEqual(board.confirm("old", "春风\n秋月"), [])
                until(lambda: len(seen) == 2 and board.now["wait"] and not board.now["wait"].get("go"))
                thread.join(3)  # shown again, then goes on by itself
            self.assertEqual((seen, out["exc"]), (["春天\n秋月", "春风\n秋月"], "到写词为止"))
            self.assertEqual(board.now["song"]["words"], "春风\n秋月")

    def test_plain_rewriting_when_no_song_text_comes_out(self):
        def broken(*a):
            raise ValueError("写不出")
        with patch.object(resing.tianci, "write", broken), patch.object(resing.rewrite, "rewrite", lambda t, theme: t.replace("春", "夏")):
            self.assertEqual(resing.new_words("春风\n啦啦啦", "", song()), "夏风\n啦啦啦")

    def test_given_words_follow_the_recording(self):
        good, poor = song(), song() | dict(kept=[dict(before=0, start=0., end=9., why="歌词不符")])
        match = dict(text="春风\n春风", notes={"春风": "请核对"}, changes=["多唱了"])
        for songs, fit, want in (({"春风": good, "春风\n春风": good}, .7, "春风\n春风"),
                                 ({"春风": good, "春风\n春风": poor}, .7, "春风"),
                                 ({"春风": good, "春风\n春风": poor}, .95, "春风\n春风"),  # sure of the match: not aligned twice
                                 ({"春风": poor, "春风\n春风": poor}, .7, "春风\n春风")):
            with tempfile.TemporaryDirectory() as d:
                d, made = Path(d), []

                def timeline(vocals, words, *a, songs=songs):
                    made.append(words)
                    out = d / f"{len(words)}.json"
                    out.write_text(json.dumps(songs[words]), encoding="utf-8")
                    return out

                def call(script, text, found, out, log, fit=fit):
                    out.write_text(json.dumps(match | dict(fit=fit)), encoding="utf-8")
                with patch.multiple(resing, timeline=timeline, call=call, heard=lambda *a: d / "h.json"):
                    _, words, _, about = resing.arrange("s", "v", "春风", d, d / "log", None)
                self.assertEqual((words, bool(about)), (want, want != "春风"))
                self.assertEqual(len(made), 2 if fit < .8 and songs["春风\n春风"] is poor else 1)

                def broken(*a):
                    raise ValueError("听不了")
                with patch.multiple(resing, timeline=timeline, heard=broken):
                    self.assertEqual(resing.arrange("s", "v", "春风", d, d / "log", None)[1:], ("春风", {}, []))
                self.assertEqual([p for p in d.iterdir() if p.suffix in (".txt", ".tmp")], [])

    def test_unusable_lines_leave_the_words(self):
        words, given = resing.without("[Verse] 春风\n啦啦啦\n秋月\n冬雪", [1], "甲乙\n啦啦啦\n丙丁\n戊己")
        self.assertEqual(words, "[Verse]\n春风\n啦啦啦\n[原声]\n冬雪")
        self.assertEqual(resing.fit(words, given), ("[Verse]\n甲乙\n啦啦啦\n[原声]\n戊己", []))

    def test_newly_heard_words_go_where_they_are_sung(self):
        s = song() | dict(kept=[dict(before=1, start=62., end=63., why="歌词没写"), dict(before=4, start=70., end=75.)])
        self.assertEqual(resing.rebuild(s, {(62., 63.): ["夏天"]}), "春\n夏天\n风\n秋月\n[原声]")

    def test_mend_keeps_only_an_improvement(self):
        gap = dict(before=4, start=70., end=75., why="歌词没写")
        with tempfile.TemporaryDirectory() as d:
            for better in (True, False):
                def timeline(vocals, words, folder, log, better=better):
                    out = Path(d) / f"{len(words)}.json"
                    out.write_text(json.dumps(song() | dict(kept=[] if better and "冬雪" in words else [gap])), encoding="utf-8")
                    return out
                with patch.multiple(resing, timeline=timeline, hear=lambda *a: [dict(rows=["冬雪"])]):
                    _, words, notes = resing.mend("v", "春风\n秋月", Path(d), None, contextlib.nullcontext)
                self.assertEqual(("冬雪" in words, bool(notes)), (better, better))

    def test_another_song_clears_the_old_result(self):
        with tempfile.TemporaryDirectory() as d:
            board = resing.Board(Path(d) / "last.json")
            board.choose(file="a.mp3", upload="/a")
            board.begin("a", resing.AUTO)
            board.go(2, sheet="x")
            board.end("failed", "停")
            self.assertRegex(board.steps(), r"已停止 · 用时 \d+ 秒 · \d\d:\d\d")
            board.choose(file="a.mp3", upload="/a", words="春风")
            self.assertEqual(board.now["message"], "停")
            board.choose(file="b.mp3", upload="/b")
            self.assertEqual((board.now["message"], board.now["sheet"], board.steps()), ("", "", ""))

    def test_chosen_song_survives_a_new_run_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            board = resing.Board(Path(d) / "last.json")
            board.choose(file="我的歌.mp3", key="k")
            board.begin("我的歌", resing.AUTO)
            self.assertEqual(resing.Board(Path(d) / "last.json").now["song"]["file"], "我的歌.mp3")

    def run_produce(self, checked, **kwargs):
        with tempfile.TemporaryDirectory() as d:
            d, ran = Path(d), []
            (d / "a.mp3").write_bytes(b"x")
            (d / "t.json").write_text(json.dumps(checked), encoding="utf-8")
            with patch.multiple(resing, CACHE=d / "cache", OUT_DIR=d, REVIEW=0, CHECK=0, ready=lambda: None, stems=lambda s, f: (d / "v", d / "b"),
                                timeline=lambda *a: d / "t.json", call=lambda script, *a, **k: ran.append(script)):
                try:
                    resing.produce(d / "a.mp3", "春风\n秋月", **kwargs)
                except Exception as exc:
                    return exc, ran

    def test_failed_check_stops_before_singing(self):
        exc, ran = self.run_produce(song([dict(line=0, kind="字时长", detail="")]))
        self.assertIsInstance(exc, resing.Rejected)
        self.assertEqual(ran, [])

    def test_given_words_must_match(self):
        exc, ran = self.run_produce(song(), mode=resing.GIVEN, given="春风来\n秋月")
        self.assertIsInstance(exc, ValueError)
        self.assertEqual(ran, [])

    def tool(self, code, folder):
        tools = Path(folder) / "tools"
        tools.mkdir()
        (tools / "run.py").write_text(code, encoding="utf-8")
        python = Path(folder) / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        return patch.multiple(resing, TOOLS=tools, SEEDVC_DIR=Path(folder), SINGER=Path(folder))

    def test_tool_error_reaches_user(self):
        with tempfile.TemporaryDirectory() as d, self.tool("print('错误：没有歌词');raise SystemExit(3)", d):
            with self.assertRaisesRegex(ValueError, "^没有歌词$"):
                resing.call("x", log=Path(d) / "log.txt")

    def test_tool_is_told_where_seed_vc_is(self):
        with tempfile.TemporaryDirectory() as d, self.tool("import os;print('错误：' + os.environ['SEEDVC_DIR']);raise SystemExit(3)", d):
            with self.assertRaises(ValueError) as caught:
                resing.call("x", log=Path(d) / "log.txt")
            self.assertEqual(str(caught.exception), d)

    def test_low_memory_stops_only_the_tool(self):
        with tempfile.TemporaryDirectory() as d, self.tool("import time;time.sleep(60)", d):
            t = time.time()
            with patch.object(resing, "free_memory", lambda: 100), self.assertRaisesRegex(ValueError, "内存不足"):
                resing.call("x", log=Path(d) / "log.txt")
            self.assertLess(time.time() - t, 10)

    def test_cancel_stops_tool(self):
        with tempfile.TemporaryDirectory() as d, self.tool("import time;print('重唱 1/9',flush=True);time.sleep(60)", d):
            told, t = [], time.time()
            with jobs.start("x") as job, self.assertRaises(jobs.Cancelled):
                job.cancelled.clear()
                import threading
                threading.Timer(1.5, job.cancelled.set).start()
                resing.call("x", tell=told.append, log=Path(d) / "log.txt")
            self.assertLess(time.time() - t, 10)
            self.assertEqual(told, ["1/9"])


if __name__ == "__main__":
    unittest.main()
