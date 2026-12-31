import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import transcribe


class TranscribeTests(unittest.TestCase):
    def test_one_phrase_per_row(self):
        self.assertEqual(transcribe.rows("春风吹过山岗，秋月照着大江。夏天，我在海边等你", 20),
                         ["春风吹过山岗", "秋月照着大江", "夏天 我在海边等你"])

    def test_other_scripts_and_invented_text_stay_original(self):
        self.assertEqual(transcribe.rows("春风吹过山岗，oh baby，yeah，秋月照着大江", 20),
                         ["春风吹过山岗", "[原声]", "秋月照着大江"])
        self.assertEqual(transcribe.rows("春风吹过山岗" * 5, 3), ["[原声]"])
        self.assertEqual(transcribe.rows("嗯。", 3), ["[原声]"])

    def test_cut_only_in_silence(self):
        voiced = np.zeros(4000, bool)
        for a, b in ((100, 900), (930, 1600), (1640, 2500), (3500, 3505)):
            voiced[a:b] = True
        self.assertEqual([(round(a, 1), round(b, 1)) for a, b in transcribe.cut(voiced)], [(.8, 16.2), (16.2, 25.2)])


if __name__ == "__main__":
    unittest.main()
