import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from songstudio import direct, resing, score, score_fix

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
    import score_notes as sn
finally:
    sys.path.pop(0)

WORDS = "春风吹过山冈，河水流向远方。\n星光照着小路；我们慢慢回家！"


class Notes(unittest.TestCase):
    def test_a_line_reads_back_as_it_was_written(self):
        for key in (0, 2, 9):
            cells = sn.parse("高处不胜寒", "2 3-5 0 5. 6. 1'", ".5 .25+.75 .5 .5 .5 1.5", key)
            self.assertEqual(sn.write(cells, key), ("2 3-5 0 5. 6. 1'", "0.5 0.25+0.75 0.5 0.5 0.5 1.5"))
        self.assertEqual(sn.parse("高", "1", "1", 2)[0], ("高", [(62, 1.)]))

    def test_mistakes_are_explained(self):
        for words, notes, beats, why in (("高处", "1 2 3", "1 1 1", "词有 2 个字"), ("高处", "1 2", "1", "拍有 1 组"), ("高处", "1 8", "1 1", "看不懂的音"),
                                         ("高处", "1 2", "1 x", "看不懂的拍数"), ("高处", "0 1 2", "1 1 1", "开头和结尾"), ("a处", "1 2", "1 1", "汉字")):
            with self.assertRaisesRegex(ValueError, why):
                sn.parse(words, notes, beats, 0)

    def sung(self, text, start, midi=60, each=.5):
        return dict(text=text, start=start, end=start + each * len(text), chars=[
            dict(text=c, start=start + i * each, end=start + (i + 1) * each, notes=[dict(start=start + i * each, end=start + (i + 1) * each, midi=midi)]) for i, c in enumerate(text)])

    def test_sung_lines_go_on_the_grid_without_overlap(self):
        got = sn.quantise([self.sung("一二三", 1.03), self.sung("四五", 2.45)], 0, 1, .25)
        self.assertEqual([(x["start"], sn.length(x["cells"])) for x in got], [(1, 1.5), (2.5, 1)])
        got = sn.quantise([self.sung("一二三", 1), self.sung("四五", 2.2)], 0, 1, .25)
        self.assertLessEqual(got[0]["start"] + sn.length(got[0]["cells"]), got[1]["start"])

    def test_missing_line_borrows_and_stays_in_its_hole(self):
        line = lambda start, text: dict(start=start, cells=[(c, [(60 + i, .5)]) for i, c in enumerate(text)])
        texts = ["一二三四", "五六七八", "甲乙丙丁"]
        sheet = {0: line(0, texts[0]), 2: line(8, texts[2])}
        self.assertEqual(sn.borrow(sheet, texts, [1, 1, 1], 40, lambda t: "C", .25, .8), [])
        self.assertEqual(sheet[1]["start"], 4)
        self.assertIn("借", sheet[1]["source"])
        self.assertEqual("".join(c for c, _ in sheet[1]["cells"]), texts[1])
        tight = {0: line(0, texts[0]), 2: line(2.25, texts[2])}  # no hole: a neighbour makes room
        self.assertEqual(sn.borrow(tight, texts, [1, 1, 1], 40, lambda t: "C", .25, .8), [])
        ends = [(tight[i]["start"], tight[i]["start"] + sn.length(tight[i]["cells"])) for i in range(3)]
        self.assertTrue(ends[0][1] <= ends[1][0] and ends[1][1] <= ends[2][0], ends)

    def test_misplaced_boundaries_are_put_right(self):
        long = self.sung("一二三", 10)
        long["chars"][0]["start"] = long["start"] = 2
        got = sn.twin([self.sung("一二三", 0), long])
        self.assertEqual((got[1]["start"], got[1]["end"]), (10, 11.5))
        line = self.sung("一二三", 0)
        line["chars"][1]["notes"] = [dict(start=.5, end=.7, midi=60), dict(start=.7, end=2, midi=64)]
        line["chars"][1]["end"] = line["chars"][2]["start"] = 2
        line["chars"][2].update(end=2.1, notes=[dict(start=2, end=2.1, midi=64)])
        self.assertEqual([c["start"] for c in sn.settle(line)["chars"]], [0, .5, .7])
        a, b = self.sung("一二", 0), self.sung("三四", 1)
        a["chars"][1]["notes"] = [dict(start=.5, end=.7, midi=60), dict(start=.7, end=1, midi=67)]
        b["chars"][0].update(end=1.1, notes=[dict(start=1, end=1.1, midi=65)])
        a, b = sn.handback([a, b])
        self.assertEqual((a["end"], b["start"], b["chars"][0]["notes"][0]["midi"], b["chars"][1]["start"]), (.7, .7, 67, 1))

    def test_tune_fits_another_number_of_characters(self):
        cells = [("一", [(60, 1.)]), ("二", [(62, .5)]), ("三", [(64, 2.)])]
        for words in ("甲乙", "甲乙丙丁", "甲乙丙丁戊己"):
            self.assertEqual("".join(c for c, _ in sn.lend(cells, words)), words)
        self.assertLessEqual(sn.length(sn.squeeze(cells, 2, .25)), 2)
        self.assertIsNone(sn.squeeze(cells, .5, .25))


class Fix(unittest.TestCase):
    LINES = ["明月几时有", "把酒问青天", "转朱阁", "但愿人长久"]

    def found(self, states, starts):
        return dict(ok=not any(states), again=[], bpm=60, lines=[dict(text=t, start=None if s else a, end=None if s else a + 3, state=s) for t, s, a in zip(self.LINES, states, starts)])

    def test_lost_and_repeated_lines_are_found(self):
        share, again = score_fix.compare(self.LINES, ["明月几时有", "把酒问轻天", "转朱阁 但愿人长久"])
        self.assertTrue(min(share) > .85 and not again, share)
        share, again = score_fix.compare(self.LINES, ["明月几时有", "把酒问青天", "把酒问青天", "但愿人长久"])
        self.assertEqual(([s < .3 for s in share], [i for _, i in again]), ([False, False, True, False], [1]))
        self.assertEqual(score_fix.compare(self.LINES, [])[0], [0] * 4)

    def test_words_get_the_time_they_need(self):
        found = self.found(["", "lost", "", ""], [0, 4, 20, 24])
        a, b, bars = score_fix.plan(found, 1, 1, 40)
        self.assertEqual((a, b, bars), (3.3, 19.85, 3))
        self.assertEqual(score_fix.plan(self.found(["", "", "", "lost"], [0, 4, 8, 12]), 3, 3, 40)[2], 0)
        self.assertEqual(score_fix.plan(found, 1, 1, 40, [1, 2, 2, 2])[2], 0)  # an interlude stays
        self.assertAlmostEqual(score_fix.plan(found, 1, 1, 40, [1, 2, 2, 2])[0], 19.85 - 6)
        self.assertEqual(score.lines_of("[Verse 1]\n明月\n[Interlude]\n[间奏]\n把酒"), ["[Verse 1]", "明月", "把酒"])

    def test_an_ending_with_words_is_no_outro(self):
        self.assertEqual(score.layout(["[Verse 1]", "明月", "[Outro]", "把酒"]).split("\n"), ["[Verse 1]", "明月", "", "[Verse 2]", "把酒"])
        self.assertIn("[Outro]", score.layout(["[Verse 1]", "明月", "[Outro]"]))

    def test_bars_are_cut_and_added_whole(self):
        t = np.arange(20 * score_fix.SR) / score_fix.SR
        x = np.stack([np.sin(2 * np.pi * 50 * t)] * 2, 1).astype(np.float32) * .3
        for bars in (2, -1):
            y = score_fix.fit(x, x, 5, 15, bars, 4.)
            self.assertAlmostEqual(len(y) / score_fix.SR, 20 - 4 * bars, 2)
            self.assertLess(abs(np.diff(y[:, 0])).max(), .02)  # no click
        z = score_fix.join(x, -x, 5, 10)
        self.assertTrue((z[:4 * score_fix.SR] == x[:4 * score_fix.SR]).all() and (z[12 * score_fix.SR:] == x[12 * score_fix.SR:]).all())

    def test_only_songs_that_sing_every_line_are_kept(self):
        tone = np.random.default_rng(1).normal(0, .1, (40 * score_fix.SR, 2)).astype(np.float32)
        heard = [["把酒"], ["把酒问青天"], ["把酒问青天", "把酒问青天"], ["随便唱唱"]]
        with patch.object(score_fix, "load", return_value=tone), patch.object(score_fix, "listen", return_value=heard) as listen, tempfile.TemporaryDirectory() as tmp:
            run = lambda states: score_fix.mend("x", "\n".join(self.LINES), self.found(states, [2, 6, 10, 12]), lambda *a: "x", Path(tmp), None, None, lambda s: None)
            songs, left = run(["", "lost", "", ""])
            self.assertEqual((len(songs), left), (1, []))
            listen.return_value = [["啊"]] * 4
            songs, left = run(["", "lost", "", ""])
            self.assertEqual((len(songs), left), (1, ["把酒问青天"]))


class Project(unittest.TestCase):
    found = dict(ok=True, lines=[], again=[], bpm=70)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for p in (patch.object(score, "HOME", self.home / "scores"), patch.object(score, "LIBRARY_DIR", self.home / "library")):
            p.start()
            self.addCleanup(p.stop)

    def test_converted_songs_are_not_listed(self):
        score.save("aa", dict(title="有谱的歌"))
        score.save("bb", dict(caption="converted", library="x.mp3"))
        self.assertEqual(score.songs(), [("有谱的歌（还没锁谱）", "aa")])

    def test_words_never_change(self):
        said = dict(title="回家", caption="slow ballad", bpm="70", key="D major", sections=[dict(tag="Verse 1", line=1), dict(tag="Chorus", line=3), dict(tag="改词", line=2)])
        got = score.describe(WORDS, lambda system, user: "好的\n" + json.dumps(said))
        self.assertEqual(score.sung(got["lyrics"]), ["春风吹过山冈", "河水流向远方", "星光照着小路", "我们慢慢回家"])
        self.assertIn("[Chorus]\n星光照着小路", got["lyrics"])
        self.assertEqual((got["bpm"], got["key"]), (70, "D major"))
        self.assertNotIn("改词", got["lyrics"])
        for bad in ("", "hello 世界", "一" * 20):
            with self.assertRaises(ValueError):
                score.check(bad)

    def make(self):
        key = score.new("回家", WORDS, "slow ballad", 70, "A minor", 90)
        (self.home / "a.mp3").write_bytes(b"x")
        score.keep_take(key, dict(path=str(self.home / "a.mp3"), seed=7))
        return key

    def tools(self, fail=False):
        """Stands in for the tools: every call that sings leaves one more version."""
        def call(tool, *args, **kw):
            if tool == "score_draft":
                self.assertEqual(args[args.index("--key") + 1], 0)  # A minor is written from C
            if tool == "score_book":
                if fail:
                    raise ValueError("唱不了")
                book = Path(args[1])
                book.mkdir(exist_ok=True)
                n = len(list(book.glob("v*.json")))
                v = dict(version=n, change=" ".join(map(str, args[2:4])), key="C", bpm=70, sung=[1], took=3., tune=[.9], left=[], differs=[1., 2.], lines=[dict(text="春", start=1.)] * 2,
                         sheet=[dict(words="春", notes="1", beats="1", bar=1, beat=1., source="补的，<b>", chords=["C"])])
                (book / f"v{n}.json").write_text(json.dumps(v))
                (book / f"v{n}.mp3").write_bytes(b"x")
                (book / "head").write_text(str(n))
        return (patch.object(resing, "ready"), patch.object(resing, "stems", return_value=("v", "b")), patch.object(resing, "timeline", return_value="t"),
                patch.object(resing, "call", call), patch.object(score_fix, "look", return_value=self.found), patch.object(direct, "prompt", return_value=self.home))

    def test_lock_change_and_return(self):
        key, tell = self.make(), lambda s: None
        with contextlib.ExitStack() as stack:
            for p in self.tools():
                stack.enter_context(p)
            score.lock(key, 1, "k", "春天", "s.wav", 64, contextlib.nullcontext, tell)
            self.assertTrue(score.locked(key))
            v = score.change(key, 1, "春，", "1", "1", 0, contextlib.nullcontext, tell)
            self.assertEqual(v["version"], 1)
        self.assertIn("只有 1.0–2.0 秒和上一版不同", score.report(v))
        self.assertIn("&lt;b&gt;", score.show(v, 1))
        score.back(key, 0)
        self.assertEqual(score.version(key)["version"], 0)
        self.assertEqual([n for _, n in score.versions(key)], [1, 0])
        self.assertTrue(score.publish(key).is_file())

    def test_a_draft_that_leaves_words_out_is_not_locked(self):
        key, tell = self.make(), lambda s: None
        self.found = dict(ok=False, again=[], bpm=70, lines=[dict(text="春风", start=1., end=2., state=""), dict(text="河水", start=None, end=None, state="lost")])
        with contextlib.ExitStack() as stack:
            for p in self.tools():
                stack.enter_context(p)
            with self.assertRaisesRegex(ValueError, "漏唱 1 句（0:02 河水）"):
                score.lock(key, 1, "k", "春天", "s.wav", 64, contextlib.nullcontext, tell)
            score.lock(key, 1, "k", "春天", "s.wav", 64, contextlib.nullcontext, tell, fill=True)
        self.assertTrue(score.locked(key))

    def test_failed_lock_keeps_the_old_book(self):
        key, tell = self.make(), lambda s: None
        with contextlib.ExitStack() as stack:
            for p in self.tools():
                stack.enter_context(p)
            score.lock(key, 1, "k", "春天", "s.wav", 64, contextlib.nullcontext, tell)
        with contextlib.ExitStack() as stack:
            for p in self.tools(fail=True):
                stack.enter_context(p)
            with self.assertRaises(ValueError):
                score.lock(key, 1, "k", "春天", "s.wav", 64, contextlib.nullcontext, tell)
        self.assertTrue(score.locked(key))
        self.assertFalse(list(score.folder(key).glob("new-*")))
        with self.assertRaises(ValueError):
            score.folder("../x")


if __name__ == "__main__":
    unittest.main()
