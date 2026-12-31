import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import accept  # noqa: E402


def syllable(reading, start, vowel, end, midi=60):
    return dict(text="x", pinyin=reading, start=start, vowel=vowel, end=end, notes=[dict(start=start, end=end, midi=midi)])


class Accept(unittest.TestCase):
    def setUp(self):
        self.chars = [syllable("en_D-UW1", .1, .15, .8), syllable("en_D-UW1", 1., 1.05, 1.8)]
        self.lines = [dict(start=.1, end=1.8, chars=self.chars)]
        self.sung = np.zeros(200), np.zeros(200), np.full(200, 261.6)

    def quiet(self, db, high):
        level, top, pitch = (x.copy() for x in self.sung)
        level[80:102], top[80:102], pitch[80:102] = db, high, 0
        return level, top, pitch

    def kinds(self, sound, original):
        return [x["kind"] for x in accept.pauses(self.lines, sound, original)]

    def test_a_line_nobody_sings(self):
        db0, f00 = np.full(600, -3.), np.full(600, 220.)
        db = db0.copy()
        db[200:400] = -80
        self.assertEqual([x["kind"] for x in accept.silent(db, db0, f00)], ["没唱"])
        self.assertEqual(accept.silent(db, np.full(600, -40.), f00), [])  # the original rests there too
        db = db0.copy()
        db[200:260] = -80  # an echo or ad-lib: a fault, but no lost line
        self.assertEqual([x["kind"] for x in accept.silent(db, db0, f00)], ["少唱一声"])
        db = db0.copy()
        db[200:230] = -80  # a short stop is no lost line
        self.assertEqual(accept.silent(db, db0, f00), [])

    def test_a_breath_where_the_singer_only_closed_the_mouth(self):
        closed, breath = self.quiet(-20, -22), self.quiet(-13, -3)
        self.assertEqual(self.kinds(breath, closed), ["多了吸气声"])
        self.assertEqual(self.kinds(closed, closed) + self.kinds(breath, breath), [])

    def test_an_added_hole(self):
        self.assertEqual(self.kinds(self.quiet(-40, -45), self.quiet(-20, -22)), ["多了停顿"])

    def test_speech_noise_is_allowed_longer_than_a_breath(self):
        self.chars[1]["pinyin"] = "en_S-IY1"
        level, top, pitch = self.quiet(-20, -22)
        level[88:101], top[88:101] = -8, -2
        self.assertEqual(self.kinds((level, top, pitch), self.quiet(-20, -22)), [])

    def test_vowels_out_of_place(self):
        found = accept.vowels(self.chars, [[-.3, .02, .1], [0., -.2, .1]])
        self.assertEqual([(x["kind"], x["at"]) for x in found], [("元音早了", 1.)])

    def test_pitch_must_miss_the_original_and_the_note(self):
        sung, octave_error, off = np.full(200, 261.6), np.full(200, 130.8), np.full(200, 311.1)
        self.assertEqual(accept.pitches(self.lines, sung, octave_error), [])
        self.assertTrue(accept.pitches(self.lines, off, sung))

    def test_only_lines_of_another_singer_may_stay(self):
        kept = [dict(start=0, end=3), dict(start=5, end=8, why="另一位歌手"), dict(start=9, end=12, why="另一位歌手")]
        found = accept.own_voice(kept, lambda a, b: .25 if a == 5 else .9)
        self.assertEqual([k["start"] for k in found], [9])

    def test_the_original_recording_itself_is_found(self):
        noise = np.random.default_rng(0).normal(size=accept.RATE * 2) * .1
        mine = np.random.default_rng(1).normal(size=accept.RATE * 2) * .1
        mine[accept.RATE:] = noise[accept.RATE:]
        self.assertEqual([(round(a, 2), round(b, 2)) for a, b in accept.original(mine, noise)], [(1., 2.)])


if __name__ == "__main__":
    unittest.main()
