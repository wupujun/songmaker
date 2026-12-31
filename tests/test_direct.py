import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from songstudio import direct, resing

WORDS = "[Chorus]\n春风吹过山冈\n河水流向远方\n星光照着小路\n我们慢慢回家"


def song(dropped=(), passed=True, problems=()):
    rows = [r for i, r in enumerate(WORDS.splitlines()[1:]) if i not in dropped]
    return dict(passed=passed, dropped=list(dropped), problems=list(problems), kept=[dict(start=9, end=10, text="x")],
                lines=[dict(text=r, start=i * 3, end=i * 3 + 2, chars=[dict(text=c, notes=[dict(midi=50, start=0, end=1)]) for c in r])
                       for i, r in enumerate(rows)])


class DirectTest(unittest.TestCase):
    def test_words_that_can_be_sung(self):
        self.assertTrue(direct.usable(WORDS))
        self.assertFalse(direct.usable("[Verse]\nhello 世界"))
        self.assertEqual(direct.short(WORDS + "\n第五句不要"), WORDS)

    def test_lost_words_are_counted(self):
        self.assertEqual(direct.heard(song(), WORDS), (1, []))
        share, lost = direct.heard(song([1]), WORDS)
        self.assertEqual((share, lost), (.75, ["河水流向远方"]))
        share, lost = direct.heard(song(passed=False, problems=[dict(line=0), dict(line=2)]), WORDS)
        self.assertEqual((share, len(lost)), (.5, 2))

    def test_octave_brings_the_melody_near_the_voice(self):
        self.assertEqual(direct.octave(song(), 62), 12)
        self.assertEqual(direct.octave(song(), 53), 0)
        self.assertEqual(direct.octave(song(), 0), 0)

    def run_sing(self, takes):
        with tempfile.TemporaryDirectory() as tmp:
            tmp, made, sung = Path(tmp), [], []
            songs = iter(takes)

            def timeline(vocals, words, folder, log, script=None):
                (folder / "t.json").write_text(json.dumps(next(songs)))
                return folder / "t.json"

            def call(tool, target, *args, **kw):
                if tool == "render_score":
                    sung.append(json.loads(Path(target).read_text()))
                if tool == "check_song":
                    args[3].mkdir()
                    (args[3] / "mix.mp3").write_bytes(b"x")
            with patch.object(direct, "OUT_DIR", tmp), patch.object(resing, "ready"), patch.object(resing, "stems", return_value=("v", "b")), \
                    patch.object(resing, "timeline", timeline), patch.object(resing, "call", call), patch.object(direct, "prompt", return_value=tmp):
                got = direct.sing(lambda n: made.append(n) or dict(path=str(tmp / "a.mp3"), seed=n), WORDS, "k", "s.wav", 62, nullcontext)
            return got, made, sung[0]

    def test_composes_again_until_every_line_is_sung(self):
        got, made, sung = self.run_sing([song([1]), song(), song()])
        self.assertEqual((made, got["lost"], got["made"]["seed"]), ([1, 2], [], 2))
        self.assertEqual(sung["lines"][0]["chars"][0]["notes"][0]["midi"], 62)
        self.assertEqual(sung["kept"], [])  # the guide's own voice never stays

    def test_uses_the_best_after_the_last_try_and_says_what_is_missing(self):
        got, made, _ = self.run_sing([song([1, 2]), song([1]), song([0, 1])])
        self.assertEqual((made, got["made"]["seed"], got["lost"]), ([1, 2, 3], 2, ["河水流向远方"]))
        self.assertIn("1 句没唱清", got["note"])

    def test_stops_when_nearly_nothing_is_sung(self):
        with self.assertRaisesRegex(ValueError, "漏唱"):
            self.run_sing([song([0, 1, 2])] * 3)
