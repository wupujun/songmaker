import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/resing"))
import score_meta as s


def char(text, a, b, *notes):
    return dict(text=text, pinyin="shan1", start=a, end=b, notes=[dict(start=x, midi=m) for x, m in notes])


class ScoreMetaTests(unittest.TestCase):
    def test_grid(self):
        rows = s.notes_on_grid([char("山", 1, 1.5, (1, 60), (1.3, 62)), char("雨", 1.52, 2, (1.52, 62))], 40, 110)
        self.assertEqual([(r[0], r[2], r[3], r[4]) for r in rows],
                         [("<SP>", 0, 1, 10), ("山", 60, 2, 15), ("山", 62, 3, 11), ("雨", 62, 2, 24), ("<SP>", 0, 1, 10)])

    def test_short_note_is_merged(self):
        rows = s.notes_on_grid([char("山", 1, 1.5, (1, 55), (1.04, 60))], 50, 75)
        self.assertEqual([(r[2], r[3], r[4]) for r in rows], [(60, 2, 25)])

    def test_no_note_or_no_room(self):
        for c in ([char("山", 1, 1.5)], [char("山", 1, 1.02, (1, 60)), char("雨", 1.02, 2, (1.02, 60))]):
            with self.assertRaises(ValueError):
                s.notes_on_grid(c, 50, 100)

    def song(self, *starts):
        return dict(passed=True, lines=[dict(start=a, end=a + 2, chars=[
            char("山", a + k * .5, a + k * .5 + .5, (a + k * .5, 60)) for k in range(4)]) for a in starts])

    def test_segments_are_cut_in_the_longest_pauses(self):
        line = lambda a, b: dict(start=a, end=b)
        rows = [line(0, 5), line(5.6, 9), line(9.02, 12), line(12.5, 16)]  # no cut at 9 s, where the voice goes on
        self.assertEqual([len(g) for g in s.phrases(rows)], [1, 3])
        self.assertEqual([len(g) for g in s.phrases([line(0, 30), line(30.1, 35)])], [1, 1])

    def test_a_line_that_runs_into_the_next_is_cut_at_its_inner_pause(self):
        row = lambda *t: dict(start=t[0], end=t[-1] + .5, chars=[dict(char("山", x, x + .5, (x, 60)), notes=[dict(start=x, end=x + .5, midi=60)]) for x in t])
        lines = [row(1, 1.5, 2, 2.9, 3.4), row(3.9, 4.4, 4.9)]  # a rest of .4 s inside, none between the lines
        self.assertEqual([[len(p["chars"]) for p in g] for g in s.phrases(s.split(lines), longest=2.5)], [[3], [2, 3]])
        cut = lambda song, moves: [[len(p["chars"]) for p in g] for g in s.phrases(s.split(
            [dict(x, chars=s.nudge(x["chars"], moves if len(x["chars"]) > 3 else {})) for x in song]), longest=2.5)]
        self.assertEqual(cut(lines, {3: -.1}), cut(lines, {}))  # moved starts do not move the cuts
        self.assertEqual(s.shares((1, 2.5), [(1, 3.9), (3.9, 5.4)]), [(0, 1, 2.5)])
        self.assertEqual(s.shares((2.9, 5.4), [(1, 3.9), (3.9, 5.4)]), [(0, 2.9, 3.9), (1, 3.9, 5.4)])
        self.assertEqual(s.shares((4.1, 5.4), [(1, 3.9), (3.9, 5.4)]), [(1, 3.9, 5.4)])  # a moved start
        self.assertEqual(len(s.split([row(1, 1.9, 2.4)])), 1)  # one syllable is not sung alone

    def test_segments_overlap_with_context(self):
        got = s.segments(self.song(1, 3.4, 5.8, 20), 30, longest=5)
        self.assertEqual([g["core"] for g in got], [[1, 5.4], [5.8, 7.8], [20, 22]])
        self.assertEqual(got[0]["time"], [600, 7200])   # two characters of the next line, then the lead
        self.assertEqual(got[1]["time"], [4000, 8200])  # two characters of the line before
        self.assertEqual(got[2]["time"], [19600, 22400])  # far from the others: no context
        for g in got:
            self.assertAlmostEqual(sum(map(float, g["duration"].split())), (g["time"][1] - g["time"][0]) / 1000)
        with self.assertRaises(ValueError):
            s.segments(dict(self.song(1), passed=False), 30)

    def test_join_swaps_at_the_quiet_moment(self):
        sr = 1000
        a, b = np.full(3000, .5, np.float32), np.full(3000, .5, np.float32)
        a[2300:2400] = b[300:400] = 0  # both silent at 2.30-2.40 s
        a[2600:], b[:200] = .9, .9     # context that must be dropped
        out, swaps = s.join([(0., a, (0.3, 2.)), (2., b, (2.6, 4.5))], sr, 6000)
        self.assertTrue(2.3 <= swaps[0] <= 2.4)
        self.assertLess(abs(out).max(), .51)
        self.assertEqual(abs(out[2340:2360]).max(), 0)
        self.assertEqual(abs(out[4900:]).max(), 0)

    def test_level_lines_is_limited(self):
        x = np.r_[np.full(1000, .1), np.full(1000, .4)].astype(np.float32)
        y = s.level_lines(x, 1000, 0, [(0, .9), (1.1, 2)], [-20, -20])
        self.assertAlmostEqual(float(y[100]), .1, 3)
        self.assertAlmostEqual(float(y[1500]), .4 * 10 ** (-3 / 20), 3)

    def test_soften_lowers_only_a_syllable_that_jumps_out(self):
        sr = 1000
        ref = np.random.default_rng(1).normal(0, .1, 5000).astype(np.float32)
        x, chars = ref * .5, [dict(start=k * .5, end=k * .5 + .5) for k in range(10)]
        self.assertEqual(s.soften(x, ref, sr, chars)[1], [])  # softer everywhere is no fault
        x[2000:2500] *= 10 ** (9 / 20)
        y, done = s.soften(x, ref, sr, chars)
        self.assertEqual([t for t, _ in done], [2.])
        self.assertAlmostEqual(20 * np.log10(np.std(y[2100:2400]) / np.std(x[2100:2400])), -5, delta=.7)
        np.testing.assert_allclose(y[3000:], x[3000:], rtol=1e-4)

    def test_known_reading(self):
        phones = {"zh_bu4", "zh_tou2", "zh_tou4", "zh_lu:4"}
        self.assertEqual(s.known_reading("bu2", "bu4", phones), "bu4")
        self.assertEqual(s.known_reading("tou5", "tou2", phones), "tou2")
        self.assertEqual(s.known_reading("lv4", "lv4", phones), "lv4")
        self.assertEqual(s.known_reading("tou5", "xx1", phones), "tou4")
        self.assertIsNone(s.known_reading("mo4", "mei2", phones))


class PolishTests(unittest.TestCase):
    def test_nudge_moves_start_and_keeps_neighbours_joined(self):
        from score_meta import nudge
        chars = [dict(text=t, start=a, end=b, notes=[dict(start=a, end=b, midi=60)]) for t, a, b in
                 (("a", 0., .5), ("b", .5, 1.), ("c", 1.4, 2.))]
        out = nudge(chars, {1: .1, 2: -.1})
        self.assertEqual([(c["start"], c["end"]) for c in out], [(0., .6), (.6, 1.), (1.4 - .1, 2.)])
        self.assertEqual(out[1]["notes"][0]["start"], .6)
        self.assertEqual(chars[1]["start"], .5)
        self.assertEqual(nudge(chars, {2: -.9})[2]["start"], 1.)

    def test_a_line_stays_in_its_segment_when_the_start_moved(self):
        self.assertTrue(s.holds((10.3, 20.), (10., 14.)))
        self.assertFalse(s.holds((14.2, 20.), (10., 14.)))

    def test_tame_lowers_only_loud_hiss(self):
        from score_meta import hiss, tame
        sr = 24000
        t = np.arange(sr) / sr
        x = .1 * np.sin(2 * np.pi * 300 * t)
        s = np.random.default_rng(0).normal(size=2400)
        s = np.diff(np.diff(s, prepend=0), prepend=0)
        x[12000:14400] = s / s.std() * .2
        y = tame(x, sr, 0.)
        self.assertGreater(hiss(x, sr).max(), 6)
        self.assertLess(hiss(y, sr).max(), 3)
        np.testing.assert_allclose(y[:11000], x[:11000])


if __name__ == "__main__":
    unittest.main()
