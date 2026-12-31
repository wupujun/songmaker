import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import seat  # noqa: E402


def syllable(reading, start, vowel, end, *midi):
    step = (end - start) / len(midi)
    return dict(text="x", pinyin=reading, start=start, vowel=vowel, end=end,
                notes=[dict(start=start + i * step, end=start + (i + 1) * step, midi=m) for i, m in enumerate(midi)])


class Seat(unittest.TestCase):
    def sung(self, *chars):
        return seat.seat(dict(lines=[dict(start=chars[0]["start"], end=chars[-1]["end"], chars=list(chars))]))["lines"][0]["chars"]

    def test_the_vowel_keeps_its_place_and_the_closure_goes_to_the_syllable_before(self):
        a, b = self.sung(syllable("en_AH0", 7., 7., 7.17, 62), syllable("en_B-IH1-G", 7.17, 7.37, 7.7, 62))
        self.assertEqual((a["end"], a["notes"][-1]["end"], b["start"], b["notes"][0]["start"]), (7.32, 7.32, 7.32, 7.32))

    def test_several_consonants_start_sooner(self):
        self.assertEqual([seat.lead(r) for r in ("en_AH0", "en_B-IH1-G", "en_S-M-AO1-L")], [0, .05, .13])

    def test_a_short_gap_is_sung_through_and_a_real_rest_stays(self):
        a, b, c = self.sung(syllable("en_D-UW1", 1., 1.05, 1.5, 64), syllable("en_D-UW1", 1.64, 1.69, 2., 64), syllable("en_AH0", 2.4, 2.4, 3., 64))
        self.assertEqual((a["end"], b["end"], c["start"]), (1.64, 2., 2.4))


if __name__ == "__main__":
    unittest.main()
