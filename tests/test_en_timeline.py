import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
from en_timeline import own  # noqa: E402


class Own(unittest.TestCase):
    def syllable(self, a, b):
        return dict(start=a, end=b, notes=[dict(start=a, end=b, midi=60)])

    def test_the_voice_beside_a_pause_belongs_to_its_neighbours(self):
        level = np.full(600, -20.)
        level[250:290] = -60
        c, d = self.syllable(1, 2), self.syllable(3.5, 4)
        own(c, d, level)
        self.assertEqual((c["end"], c["notes"][0]["end"], d["start"], d["notes"][0]["start"]), (2.5, 2.5, 2.9, 2.9))

    def test_a_real_rest_stays(self):
        level = np.full(600, -20.)
        level[200:350] = -60
        c, d = self.syllable(1, 2), self.syllable(3.5, 4)
        own(c, d, level)
        self.assertEqual((c["end"], d["start"]), (2, 3.5))


if __name__ == "__main__":
    unittest.main()
