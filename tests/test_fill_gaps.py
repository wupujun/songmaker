import sys
import unittest
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("scripts/resing", "scripts")]
import align_core as core  # noqa: E402
import fill_gaps as fg  # noqa: E402


def line(start, end, text="甲"):
    return dict(text=text, start=start, end=end, chars=[dict(text=text, start=start, vowel=start + .1, end=end,
                                                             notes=[dict(start=start, end=end, midi=60)])])


class FillGaps(unittest.TestCase):
    def test_missing_lines_come_with_their_neighbours(self):
        self.assertEqual(fg.groups([3, 7, 8], 10), [(1, 5, [3]), (5, 9, [7, 8])])

    def test_a_squeezed_line_gets_its_time_back(self):
        voiced = np.zeros(2100, bool)
        voiced[0:900] = voiced[1000:2000] = True  # two sung phrases with a second of silence between them

        def spread(n, a, b):
            step = (b - a) / 10
            return dict(start=a, end=b, chars=[dict(start=a + i * step, end=a + (i + 1) * step) for i in range(10)])
        wrong = spread(0, 0., 9.)
        for i, c in enumerate(wrong["chars"][3:]):  # its second half pushed behind the silence
            c.update(start=10 + i * .1, end=10.1 + i * .1)
        wrong["end"] = 10.7
        rows = {0: wrong, 1: spread(1, 10.7, 20.)}
        better = fg.squeezed(rows, voiced, spread)
        self.assertEqual(sorted(better), [0, 1])
        self.assertAlmostEqual(better[0]["end"], 9.5, 1)
        good = {0: spread(0, 0., 9.), 1: spread(1, 10., 20.)}
        self.assertEqual(fg.squeezed(good, voiced, lambda *x: self.fail("nothing to do")), {})

    def test_a_song_is_cut_at_its_pauses(self):
        spots = [(0, 5), (5, 10), (10, 16), (20, 25), (25, 30), (30, 36)]
        self.assertEqual(fg.pieces(spots), [(0, 2), (3, 5)])
        covered = [n for a, b in fg.pieces([(i * 4, i * 4 + 4) for i in range(40)]) for n in range(a, b + 1)]
        self.assertEqual(covered, list(range(40)))

    def test_a_line_longer_than_a_piece_still_gets_one(self):
        self.assertEqual(fg.pieces([(0, 40), (41, 45)]), [(0, 0), (1, 1)])

    def test_a_twin_lends_its_notes_only_at_the_same_speed(self):
        got = fg.lend(line(10, 12), 50, 52.1)
        self.assertEqual((got["start"], got["chars"][0]["notes"][0]["end"]), (50, 52))
        self.assertIsNone(fg.lend(line(10, 12), 50, 53))

    def test_found_lines_leave_the_original_voice(self):
        song = dict(lines=[line(0, 2), line(4, 6)], dropped=[1], kept=[dict(start=2, end=4, why="x"), dict(start=8, end=9)])
        got = fg.place(song, {1: line(2.1, 3.9)}, 3)
        self.assertEqual([x["start"] for x in got["lines"]], [0, 2.1, 4])
        self.assertEqual((got["dropped"], [k["start"] for k in got["kept"]]), ([], [8]))


class Viterbi(unittest.TestCase):
    def test_compiled_and_plain_walk_agree(self):
        r = np.random.default_rng(1)
        for _ in range(10):
            T, S = int(r.integers(30, 80)), int(r.integers(2, 12))
            args = (r.normal(size=(T, S)).astype(np.float32), np.zeros(S), r.random(S) < .3, r.random(S) < .3, r.normal(size=(T, 2)))
            a, b = core._forward(*(x.copy() for x in args)), core._walk()(*(x.copy() for x in args))
            self.assertTrue((a[0] == b[0]).all() and np.array_equal(a[1], b[1]))


if __name__ == "__main__":
    unittest.main()
