import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
from songstudio import edit  # noqa: E402
import edit_lines  # noqa: E402


def char(text, a, b, reading="ni3"):
    return dict(text=text, pinyin=reading, start=a, vowel=a + .02, end=b, notes=[dict(start=a, end=b, midi=60)])


def line(a, *texts):
    chars = [char(t, a + i * .5, a + i * .5 + .5) for i, t in enumerate(texts)]
    return dict(text="".join(texts), start=a, end=a + len(texts) * .5, chars=chars)


class Edit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for name, value in (("HOME", root / "projects"),):
            p = patch.object(edit, name, value)
            p.start()
            self.addCleanup(p.stop)
        made = root / "made"
        (made / "sung/part1").mkdir(parents=True)
        song = dict(passed=True, kept=[], lines=[line(1., "甲", "乙"), line(5., "丙", "丁", "戊")])
        for name in ("old.json", "song.json"):
            (made / name).write_text(json.dumps(song), encoding="utf-8")
        for name in ("vocals.wav", "no_vocals.wav", "clean.wav", "sung/part1/seg000.wav", "sung/part1/seg001.wav"):
            (made / name).write_bytes(name.encode())
        (made / "sung/part1/score.json").write_text(json.dumps([dict(index=0, core=[1, 2]), dict(index=1, core=[5, 6.5])]))
        (made / "report.json").write_text("{}")
        (made / "faults.json").write_text(json.dumps(dict(faults=[dict(at=5.4, kind="元音早了")])), encoding="utf-8")
        self.key = edit.keep(made / "vocals.wav", made / "no_vocals.wav", made / "old.json", made / "song.json",
                             made / "sung", made, ["甲乙", "丙丁戊"])

    def test_everything_is_kept_and_only_changed_lines_are_found(self):
        self.assertTrue(edit.has(self.key))
        self.assertFalse(edit.has("../x") or edit.has(None))
        self.assertEqual(edit.compare(self.key, "甲乙\n丙丁己"), ({1: "丙丁己"}, []))
        self.assertEqual(edit.segments(edit.folder(self.key), [1]), [1])
        self.assertEqual(len(edit.faults(edit.folder(self.key), [1])), 1)
        self.assertEqual(edit.faults(edit.folder(self.key), [0]), [])

    def test_wrong_counts_are_explained(self):
        self.assertIn("需要 3 个字，现在 2 个字", edit.compare(self.key, "甲乙\n丙丁")[1][0])
        self.assertIn("现在有 1 句", edit.compare(self.key, "甲乙")[1][0])

    def test_a_mix_makes_a_new_version_and_leaves_the_old_one(self):
        before = {p.name: p.read_bytes() for p in edit.folder(self.key).glob("*")if p.is_file()}
        with patch.object(edit, "mix", lambda home, s: (home / "mix.mp3").write_bytes(b"new")):
            key, notes = edit.change(self.key, "甲乙\n丙丁戊", settings=dict(voice=120))
        self.assertEqual(edit.read(key)["mix"]["voice"], 120)
        self.assertEqual(edit.read(key)["parent"], self.key)
        self.assertEqual(before, {p.name: p.read_bytes() for p in edit.folder(self.key).glob("*") if p.is_file()})
        self.assertEqual(notes, ["已按新的设置混音。"])

    def test_nothing_changed(self):
        with self.assertRaisesRegex(ValueError, "没有改动"):
            edit.change(self.key, "甲乙\n丙丁戊")

    def test_a_failure_leaves_nothing_behind(self):
        with patch.object(edit.resing, "ready"), patch.object(edit.resing, "call", side_effect=ValueError("停")):
            with self.assertRaises(ValueError):
                edit.change(self.key, "甲乙\n丙丁己")
        self.assertEqual([p.name for p in edit.HOME.iterdir()], [self.key])

    def test_changed_line_sings_only_its_segment(self):
        calls = []

        def call(tool, *args, **kw):
            calls.append((tool, args))
            if tool == "edit_lines":
                Path(args[4]).write_text(Path(args[1]).read_text(encoding="utf-8"), encoding="utf-8")
            if tool == "check_song":
                Path(args[4]).mkdir()
                for n in ("clean.wav", "report.json"):
                    (Path(args[4]) / n).write_text("{}")
            if tool == "accept":
                (Path(args[2]) / "faults.json").write_text(json.dumps(dict(faults=[])))
        with patch.object(edit.resing, "ready"), patch.object(edit.resing, "call", call), patch.object(edit, "mix"):
            key, notes = edit.change(self.key, "甲乙\n丙丁己")
        self.assertEqual([c[0] for c in calls], ["edit_lines", "render_score", "check_song", "accept"])
        self.assertEqual(calls[1][1][calls[1][1].index("--only") + 1], "[1]")
        self.assertEqual(edit.read(key)["lines"], ["甲乙", "丙丁己"])
        self.assertIn("第 2 句", notes[0])

    def adopt(self, passed):
        import numpy as np
        import soundfile as sf
        root = Path(self.tmp.name)
        for name in ("v.wav", "b.wav"):
            sf.write(root / name, np.zeros((44100 * 8, 2), "float32"), 44100)
        (root / "t.json").write_text(json.dumps(dict(passed=passed, kept=[], lines=[line(1., "甲", "乙")])), encoding="utf-8")

        def call(tool, *args, **kw):
            (Path(args[2]) / "part1/score.json").write_text(json.dumps([dict(index="0", time=[500, 2500], core=[1, 2])]))
        with patch.object(edit.resing, "ready"), patch.object(edit.resing, "home", return_value=root), \
             patch.object(edit.resing, "stems", return_value=(root / "v.wav", root / "b.wav")), \
             patch.object(edit.resing, "timeline", return_value=root / "t.json"), \
             patch.object(edit.resing, "arrange", return_value=(root / "t.json",)), patch.object(edit.resing, "call", call):
            return edit.adopt(root / "song.mp3", "甲乙")

    def test_a_song_with_only_its_sound_becomes_editable(self):
        key, note = self.adopt(True)
        self.assertEqual((edit.read(key)["lines"], note), (["甲乙"], ""))
        self.assertTrue((edit.folder(key) / "sung/part1/seg000.wav").is_file())
        self.assertEqual(edit.compare(key, "甲丙"), ({0: "甲丙"}, []))

    def test_words_that_do_not_fit_leave_voice_and_mix(self):
        key, note = self.adopt(False)
        self.assertEqual(edit.read(key)["lines"], [])
        self.assertIn("人声和混音可以改", note)

    def test_new_line_keeps_times_and_checks_the_count(self):
        old = line(1., "甲", "乙")
        new = edit_lines.renew(old, "你好", [("你", "ni3", None), ("好", "hao3", None)], None)
        self.assertEqual([(c["text"], c["start"], c["beat"]) for c in new["chars"]], [("你", 1., 1.02), ("好", 1.5, 1.52)])
        with self.assertRaisesRegex(ValueError, "需要 2"):
            edit_lines.renew(old, "你", [("你", "ni3", None)], None)


if __name__ == "__main__":
    unittest.main()
