"""唱坏的小段重唱、挑哪一遍、整首不许变差：improve 和 resinger.extract。模型和打分是假的。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from songstudio import improve, resinger  # noqa: E402

LINES = ["春风", "回家", "明月"]


def scores(*lines, real=.8):
    return dict(total=.7, real=real, heard=9, mean=round(sum(lines) / len(lines), 3), lines=list(lines))


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.features = self.dir / "features.json"
        self.features.write_text(json.dumps(dict(vocals=str(self.dir / "v.wav"), backing="b", curve=dict(f0=[6000] * 500))))

    def take(self, out, *_, **__):
        """三句，一句一小段。声音文件里写着是哪一遍唱的。"""
        (out / "sung/part1").mkdir(parents=True)
        for i in range(3):
            (out / f"sung/part1/seg00{i}.wav").write_text("first")
        (out / "sung/part1/score.json").write_text(json.dumps([dict(index=str(i), core=[i * 3, i * 3 + 2]) for i in range(3)]))
        (out / "vocal.wav").write_text("first first first")
        (out / "take.json").write_text(json.dumps(dict(features=str(self.features), lines=LINES, times=[[i * 3, i * 3 + 2] for i in range(3)], changed=[], settings=dict(shift=0, seed=1, guidance=2., card=0))))

    def render(self, tool, *args, **_):
        self.assertEqual(tool, "render_score")
        args = [str(a) for a in args]
        only = json.loads(args[args.index("--only") + 1])
        for f in [args[2], *(x[0] for x in (json.loads(args[args.index("--also") + 1]) if "--also" in args else []))]:
            for i in only:
                (Path(f) / f"part1/seg{int(i):03}.wav").write_text(Path(f).name)
        self.only = only

    def joined(self, out, sung, name, log):
        sound = out / f"{name}.wav"
        sound.write_text(" ".join((sung / f"part1/seg00{i}.wav").read_text() for i in range(3)))
        return sound


class Improve(Folder):
    def run_it(self, *tables, **more):
        """tables：先后每次打分的结果。"""
        out, given = self.dir / "take", iter(tables)
        self.take(out)
        with mock.patch.object(improve, "score", lambda *_: next(given)), mock.patch.object(improve.resing, "call", self.render), mock.patch.object(improve, "put_together", self.joined):
            return improve.improve(self.dir / "song.mp3", out, tell=lambda _: None, **more), out

    def test_only_scores_without_leave(self):
        got, out = self.run_it([scores(.9, .5, .9)])
        self.assertEqual((got["passed"], got["rounds"], got["weak"][0]["line"], (out / "best.wav").exists()), (False, [], "春风", False))

    def test_a_better_round_is_kept(self):
        tries = [scores(.9, .5, .9)] * 3 + [scores(.9, .9, .9)]
        got, out = self.run_it([scores(.9, .5, .9)], tries, [scores(.9, .9, .9)], go=True)
        self.assertEqual((got["passed"], got["rounds"][0]["kept"], (out / "best.wav").read_text().split()[1]), (True, True, "round1-3"))

    def test_a_round_that_hurts_a_line_is_dropped(self):
        got, out = self.run_it([scores(.9, .5, .9)], [scores(.9, .9, .9)] * 4, [scores(.7, .9, .9)], go=True)
        self.assertEqual((got["rounds"][0]["kept"], got["best"]["lines"], (out / "best.wav").exists()), (False, [.9, .5, .9], False))

    def test_mark_brings_the_line(self):
        got, _ = self.run_it([scores(.95, .95, .95)], marks=[3.5])
        self.assertFalse(got["passed"])


class Extract(Folder):
    def test_words_of_another_song_are_told(self):
        found = self.dir / "found.json"
        found.write_text(json.dumps([dict(rows=["春风又绿江南岸 明月何时照我还"])]))
        for fit, given, told in ((.05, "完全不同的一首歌的词", "不是这段录音唱的"), (.3, "春风", "只有录音里的一部分"), (.9, "春风又绿江南岸 明月何时照我还", "")):
            with mock.patch.object(resinger.resing, "heard", lambda *_: found), mock.patch.object(resinger.resing, "match", lambda *_: dict(fit=fit)):
                got = resinger.unfit("s", given, self.dir, None)
            self.assertEqual(told in got and bool(told) == bool(got), True, got)
        with mock.patch.object(resinger.resing, "heard", lambda *_: None):
            self.assertEqual(resinger.unfit("s", "词", self.dir, None), "")

    def test_several_voices_are_warned_of(self):
        low, high = resinger.LAYERED
        self.assertEqual([bool(resinger.warning(x)) for x in (low - .001, low, high)], [False, True, True])
        self.assertIn("量不准", resinger.warning(high))
        self.assertNotIn("量不准", resinger.warning(low))

        def call(tool, *args, **_):
            next(Path(a) for a in args if str(a).endswith("layers.json")).write_text(json.dumps(dict(layered=1.)))
        with mock.patch.object(resinger.resing, "call", call):
            self.assertIn("量不准", resinger.layers(self.features))
        self.assertIn("量不准", resinger.layers(self.features))  # 量过的不再量

    def test_measured_once(self):
        song, calls = dict(passed=True, problems=[], kept=[], dropped=[], lines=[]), []
        for n in ("song.mp3", "v.wav", "b.wav"):
            (self.dir / n).write_bytes(b"x")
        (self.dir / "t.json").write_text(json.dumps(song))

        def call(tool, source, out, **_):
            calls.append(tool)
            Path(out).write_text(json.dumps(dict(f0=[0.] * 50, db=[-90.] * 50)))
        give = dict(vocals=self.dir / "v.wav", backing=self.dir / "b.wav", timeline=self.dir / "t.json", out=self.dir / "f")
        with mock.patch.object(resinger.resing, "ready"), mock.patch.object(resinger.resing, "home", lambda s: self.dir), mock.patch.object(resinger.resing, "call", call):
            one = resinger.extract(self.dir / "song.mp3", **give)
            self.assertEqual((resinger.extract(self.dir / "song.mp3", **give), calls), (one, ["voice_curve"]))
            (self.dir / "v.wav").write_bytes(b"y")  # 人声换了要重新量
            resinger.extract(self.dir / "song.mp3", **give)
            self.assertEqual(len(calls), 2)
            (self.dir / "t.json").write_text(json.dumps(dict(song, passed=False, problems=[])))
            with self.assertRaises(resinger.resing.Rejected):
                resinger.extract(self.dir / "song.mp3", **give)


if __name__ == "__main__":
    unittest.main()
