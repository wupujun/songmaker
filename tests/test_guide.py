"""What is kept of a recorded demonstration, without models."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import guide


class GuideTest(unittest.TestCase):
    def test_level_is_that_of_the_vowel(self):
        db = np.r_[np.full(10, -60.), np.full(40, -20.), np.full(50, -30.)]
        chars = [dict(text="斑", start=0., vowel=.2, end=1., score=.3), dict(text="白", start=1., vowel=1.1, end=2., score=.4)]
        got = guide.measured(chars, np.zeros(100), db)
        self.assertEqual([c["db"] for c in got["chars"]], [-20., -30.])
        self.assertEqual(len(got["f0"]), 100)

    def test_tries_are_parted_by_long_silence(self):
        db = np.full(1000, -80.)
        db[150:250], db[400:500], db[520:800] = -20, -20, -20  # a false start, then a line with a short breath in it
        self.assertEqual([(round(a, 1), round(b, 1)) for a, b in guide.tries(db, 1.)], [(2.7, 5.4), (7.7, 16.4)])
        self.assertEqual(len(guide.tries(db, 3.)), 1)

    def test_a_try_that_breaks_off_loses(self):
        self.assertLess(guide.clear([.4] * 6 + [.03] * 4), guide.clear([.3] * 9 + [.08]))


if __name__ == "__main__":
    unittest.main()
