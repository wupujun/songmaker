import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from songstudio import resinger


def line(text, start, readings):
    chars = [dict(text=c, pinyin=p, start=start + i, end=start + i + 1, vowel=start + i + .2,
                  notes=[dict(start=start + i, end=start + i + 1, midi=60)]) for i, (c, p) in enumerate(zip(text, readings))]
    return dict(text=text, start=start, end=start + len(text), chars=chars)


def song(*lines):
    return dict(passed=True, problems=[], dropped=[], kept=[dict(start=9, end=10)], lines=list(lines))


OLD = song(line("春风", 1, ["chun1", "feng1"]), line("回家", 4, ["hui2", "jia1"]))
F0 = [6000.] * 400


class ResingerTest(unittest.TestCase):
    def test_same_words_keep_the_curve(self):
        row, plain = resinger.curve_for(OLD, OLD, F0)
        self.assertEqual(plain, [])
        self.assertNotIn(None, row)
        self.assertAlmostEqual(row[60], 261.63, 1)
        self.assertEqual((row[10], row[180], row[390]), (0, 0, 0))  # pauses have no pitch

    def test_new_character_is_quiet_until_its_vowel(self):
        new = song(line("春山", 1, ["chun1", "shan1"]), OLD["lines"][1])
        f0 = list(F0)
        f0[110:115] = [0.] * 5  # the old consonant
        row, _ = resinger.curve_for(OLD, new, f0)
        self.assertEqual(row[100:109], [0.] * 9)
        self.assertTrue(all(x > 0 for x in row[109:150]))

    def test_line_with_other_times_follows_its_notes(self):
        moved = line("春风", 1, ["chun1", "feng1"])
        moved["chars"][1]["start"] += .3
        row, plain = resinger.curve_for(OLD, song(moved, OLD["lines"][1]), F0)
        self.assertEqual(plain, [0])
        self.assertIsNone(row[80])
        self.assertIsNotNone(row[210])
        row, plain = resinger.curve_for(OLD, song(line("春风吹", 1, ["chun1", "feng1", "chui1"])), F0)
        self.assertEqual(plain, [0])

    def test_shift_moves_the_curve(self):
        new = json.loads(json.dumps(OLD))
        for c in (c for x in new["lines"] for c in x["chars"]):
            c["notes"][0]["midi"] -= 12
        row, plain = resinger.curve_for(OLD, new, F0, -12)
        self.assertEqual(plain, [])
        self.assertAlmostEqual(row[60], 130.81, 1)

    def test_breath_is_sound_without_pitch_before_a_line(self):
        f0, db = [0.] * 400, [-90.] * 400
        db[60:140] = [-20.] * 80
        db[180:195] = [-50.] * 15
        self.assertEqual(resinger.breaths(OLD["lines"], f0, db), [(3.6, 3.9)])

    def test_long_line_is_cut_at_a_pause(self):
        self.assertEqual(resinger.halved("春风 又绿江南岸 明月何时\n回家", {"春风 又绿江南岸 明月何时"}), "春风 又绿江南岸\n明月何时\n回家")
        self.assertEqual(resinger.halved("春风又绿江南岸", {"春风又绿江南岸"}), "春风又绿江南岸")

    def test_words_come_from_the_song_when_none_are_given(self):
        calls = []
        r = resinger.resing
        with patch.object(r, "published", return_value=None), patch.object(r, "recognise", return_value="春风"), \
                patch.object(r, "mend", side_effect=lambda v, w, *a: calls.append(w) or ("t", w, {"春风": "自动补听的"})), \
                patch.object(resinger, "unhurried", side_effect=lambda f, *a: f):
            self.assertEqual(resinger.words_of(Path("a.mp3"), "v", "", "f", "l"), ("t", "听写", [], {"春风": "自动补听的"}))
        self.assertEqual(calls, ["春风"])
        with patch.object(r, "published", return_value=None), patch.object(r, "recognise", return_value=""):
            with self.assertRaisesRegex(ValueError, "没有听出歌词"):
                resinger.words_of(Path("a.mp3"), "v", "", "f", "l")

    def test_words_of_another_song_are_not_used(self):
        r, heard = resinger.resing, [dict(rows=["春风又绿江南岸", "明月何时照我还"])]
        for given, fit, used in (("床前明月光", 0., False), ("春风又绿", .4, False), ("春风又绿江南岸明月何时照", .4, True), ("春风", .9, True)):
            with patch.object(r, "heard", return_value="h"), patch.object(resinger, "load", return_value=heard), \
                    patch.object(r, "match", return_value=dict(fit=fit)):
                self.assertEqual(resinger.unfit("a.mp3", given, "f", "l") == "", used, given)
        with patch.object(resinger, "unfit", return_value="不是这首"), patch.object(r, "published", return_value=None), \
                patch.object(r, "recognise", return_value="春风"), patch.object(r, "mend", return_value=("t", "春风", {})), \
                patch.object(resinger, "unhurried", side_effect=lambda f, *a: f):
            self.assertEqual(resinger.words_of(Path("a.mp3"), "v", "别的歌", "f", "l"), ("t", "听写", ["不是这首"], {}))

    def test_only_passages_heard_better_are_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp, sung = Path(tmp), []
            (tmp / "sung/part1").mkdir(parents=True)
            resinger.save(tmp / "target.json", OLD)
            resinger.save(tmp / "sung/part1/score.json", [dict(index=0, core=[1, 3]), dict(index=1, core=[4, 6])])
            for n in (0, 1):
                (tmp / f"sung/part1/seg00{n}.wav").write_text("old")
            job = resinger.Job(tmp, tmp, tmp, tmp / "target.json", None, None, 1, tmp, tmp / "log.txt", guidance=.5)

            def again(folder, guidance, only, seed, also):
                sung.append((guidance, only, seed, [x for _, x in also]))
                for d in [folder, *(Path(x) for x, _ in also)]:
                    for n in only:
                        (d / f"part1/seg00{n}.wav").write_text("new")
            heard = [[{0: .5, 1: .5}], [{0: 1., 1: .5}, {0: .9, 1: .4}], [{1: .7}]]
            with patch.object(resinger, "heard_right", side_effect=lambda *a: heard.pop(0)), \
                    patch.object(resinger, "together"), patch.object(resinger, "join", side_effect=lambda job, a, b: tmp / b):
                self.assertEqual(resinger.clearer(job, again, tmp / "joined"), tmp / "joined-mixed")
            self.assertEqual(sung, [(.5, [0, 1], 1001, [2001, 4001, 5001]), (1., [1], 3001, [])])
            self.assertEqual([(tmp / f"sung/part1/seg00{n}.wav").read_text() for n in (0, 1)], ["new", "new"])
            self.assertEqual(job.notes["clear"], dict(sung_again=3, better=2, guidance=[.5, 1.], unclear=["回家"]))

    def test_singing_without_a_line_is_kept(self):
        db = [-90.] * 400
        for a, b in ((50, 150), (200, 300), (320, 390)):
            db[a:b] = [-20.] * (b - a)
        song = resinger.claim(dict(OLD, kept=[]), dict(f0=[6000.] * 400, db=db))
        self.assertEqual([(k["start"], k["end"], k["before"]) for k in song["kept"]], [(6.4, 7.8, 4)])
        self.assertEqual(resinger.claim(song, dict(f0=[6000.] * 400, db=db)), song)

    def run_sing(self, tmp, **more):
        """A take with a pretended engine."""
        seen = []

        def run(job):
            seen.append(job)
            (job.out / "x.wav").write_bytes(b"sound")
            return job.out / "x.wav"
        features = tmp / "features.json"
        features.write_text(json.dumps(dict(song=OLD, vocals="/v.wav", backing="/b.wav", curve=dict(f0=F0, db=[]))))
        engine = resinger.Engine(run, frozenset(("words", "curve")), "假的")
        with patch.dict(resinger.ENGINES, fake=engine), patch.object(resinger.resing, "ready"), patch.object(resinger.resing, "clean_backing", side_effect=lambda f: f):
            take = resinger.load(resinger.sing(features, tmp / "out", engine="fake", **more))
        return take, seen[0]

    def test_take_says_what_was_used_and_lost(self):
        with tempfile.TemporaryDirectory() as tmp:
            take, job = self.run_sing(Path(tmp))
            self.assertEqual(take["used"], ["字和读音", "音高起伏（滑音、颤音）"])
            self.assertIn("气声", take["lost"])
            self.assertEqual((job.guidance, job.finish), (resinger.GUIDANCE, True))
            self.assertEqual((take["lines"], take["times"], take["changed"]), (["春风", "回家"], [[1, 3], [4, 6]], []))
            self.assertEqual((Path(tmp) / "out/vocal.wav").read_bytes(), b"sound")
            with self.assertRaisesRegex(ValueError, "已经有一次"):
                self.run_sing(Path(tmp))

    def test_score_only_and_another_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            voice = Path(tmp) / "voice"
            voice.mkdir()
            (voice / "prompt.json").write_text("[]")
            take, job = self.run_sing(Path(tmp), follow="score", voice=str(voice))
            self.assertIsNone(job.curve)
            self.assertEqual((job.guidance, job.finish), (None, False))
            self.assertIn("音高起伏（滑音、颤音）", take["lost"])
            self.assertEqual(resinger.load(job.target)["kept"], [])
            self.assertEqual(job.voice, voice.resolve())

    def test_batch_goes_on_after_a_failure_and_skips_what_is_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp, calls = Path(tmp), []
            (tmp / "w.txt").write_text("春风\n回家")

            def sing(features, out, **more):
                calls.append(out.name)
                if more.get("seed") == 2:
                    raise ValueError("唱不了")
                out.mkdir(parents=True, exist_ok=True)
                return resinger.save(out / "take.json", dict(seconds={"合计": 1}))
            tasks = [dict(name=f"t{n}", song="a.wav", lyrics=str(tmp / "w.txt"), seed=n) for n in (1, 2, 3)]
            with patch.object(resinger, "extract", return_value=tmp / "f.json"), patch.object(resinger, "sing", sing), \
                    patch.object(resinger.jobs, "BUSY", tmp / "none"):
                rows = resinger.batch(tasks, tmp / "out", lambda text: None)
                self.assertEqual([r.get("error") for r in rows], [None, "唱不了", None])
                rows = resinger.batch(tasks, tmp / "out", lambda text: None)
            self.assertEqual([r.get("kept", False) for r in rows], [True, False, True])
            self.assertEqual(calls, ["t1", "t2", "t3", "t2"])
            self.assertEqual(resinger.load(tmp / "out/summary.json"), rows)
        with self.assertRaisesRegex(ValueError, "不同的 name"):
            resinger.batch([dict(name="a"), dict(name="a")], "x")

    def test_wrong_requests_are_told(self):
        with self.assertRaisesRegex(ValueError, "没有这个重唱模型"):
            resinger.sing("x", "y", engine="none")
        with self.assertRaisesRegex(ValueError, "只能给一个"):
            resinger.sing("x", "y", words="a", target="b")


if __name__ == "__main__":
    unittest.main()
