import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
try:
    import hum
except ImportError:  # librosa lives in the other environment
    hum = None

NAMES = ["SP", "zh/l", "zh/a", "zh/d", "zh/u"]


@unittest.skipIf(hum is None, "needs librosa")
class Hum(unittest.TestCase):
    def sing(self, plan):
        """Frame scores for [(phone, seconds)] with an edge at every change."""
        model = SimpleNamespace(sr=100, hop=1, vocab={"vocab": {n: i for i, n in enumerate(NAMES)}},
                                words={"la": ["l", "a"], "da": ["d", "a"], "lu": ["l", "u"], "a": ["a"]})
        frames = [NAMES.index(p) for p, s in plan for _ in range(round(s * 100))]
        logits = np.full((len(NAMES), len(frames)), -8.)
        logits[frames, np.arange(len(frames))] = 8.
        edge = np.where(np.r_[True, np.diff(frames) != 0], 6., -6.)
        return hum.grid(model, logits, edge)

    def test_syllables_are_found_without_lyrics(self):
        got = self.sing([("SP", .2), ("zh/l", .05), ("zh/a", .3), ("zh/d", .05), ("zh/a", .4), ("SP", .3), ("zh/l", .05), ("zh/u", .3), ("SP", .2)])
        self.assertEqual([x[3] for x in got], ["la", "da", "lu"])
        self.assertAlmostEqual(got[1][2], .6, delta=.03)

    def test_a_held_vowel_stays_one_syllable(self):
        self.assertEqual(len(self.sing([("SP", .2), ("zh/l", .05), ("zh/a", 3.), ("SP", .2)])), 1)

    def test_lines_end_at_breaths(self):
        row = [(k * .4 + (1 if k > 3 else 0), k * .4 + .4 + (1 if k > 3 else 0), 0, "la") for k in range(8)]
        self.assertEqual([len(x) for x in hum.lines(row)], [4, 4])

    def test_long_runs_are_cut(self):
        row = [(k * .4, k * .4 + .4, 0, "la") for k in range(30)]
        self.assertTrue(all(len(x) <= 12 for x in hum.lines(row)))


if __name__ == "__main__":
    unittest.main()
