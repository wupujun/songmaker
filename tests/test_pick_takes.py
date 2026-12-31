import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
from pick_takes import choose  # noqa: E402

GOOD, LATE, SLURRED = (0., 0., .2), (.3, .3, .2), (0., 0., .001)


class PickTakes(unittest.TestCase):
    def test_each_segment_gets_its_best_take(self):
        starts, segments = [0, 1, 5, 6], [(0, 2), (5, 7)]
        self.assertEqual(choose(starts, segments, [[GOOD, GOOD, LATE, GOOD], [GOOD, LATE, GOOD, GOOD]]), [0, 1])

    def test_a_distorted_syllable_counts_although_it_is_on_time(self):
        self.assertEqual(choose([0, 1], [(0, 2)], [[GOOD, SLURRED], [GOOD, GOOD]]), [1])

    def test_first_take_wins_a_tie(self):
        self.assertEqual(choose([0], [(0, 1)], [[GOOD], [GOOD]]), [0])


if __name__ == "__main__":
    unittest.main()
