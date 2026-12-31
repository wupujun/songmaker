import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "resing"))
from relyric import correct, make_room, relyric


def song(passed=True):
    chars = [dict(text=t, start=i, end=i + 1, pinyin="a1", score=.1, notes=[dict(midi=60 + i)]) for i, t in enumerate("春天来")]
    return dict(passed=passed, lines=[dict(text="春天 来", start=0, end=3, chars=chars)])


class Relyric(unittest.TestCase):
    def test_keeps_times_and_notes(self):
        old = song()
        new = relyric(old, [["秋风", "起"]], ["qiu1", "feng1", "qi3"])
        self.assertEqual(new["lines"][0]["text"], "秋风 起")
        for a, b in zip(old["lines"][0]["chars"], new["lines"][0]["chars"]):
            self.assertEqual((a["start"], a["end"], a["notes"]), (b["start"], b["end"], b["notes"]))
        self.assertEqual([c["pinyin"] for c in new["lines"][0]["chars"]], ["qiu1", "feng1", "qi3"])
        self.assertEqual(old["lines"][0]["chars"][0]["text"], "春")

    def test_rejects_other_layouts(self):
        for lines, n in (([["秋风起"]], 3), ([["秋", "风起"]], 3), ([["秋风", "起了"]], 4), ([["秋风", "起"]] * 2, 6)):
            with self.assertRaises(ValueError):
                relyric(song(), lines, ["a1"] * n)
        with self.assertRaises(ValueError):
            relyric(song(False), [["秋风", "起"]], ["a1"] * 3)

    def test_corrects_readings(self):
        self.assertEqual(correct("花落了", ["hua1", "la4", "le5"], ["落了=luo4 le5"]), ["hua1", "luo4", "le5"])
        for fix in ("落了=luo4", "没有=mei2 you3"):
            with self.assertRaises(ValueError):
                correct("花落了", ["hua1", "la4", "le5"], [fix])

    def test_a_stop_gets_time_where_a_vowel_was(self):
        def char(text, pinyin, a, b):
            return dict(text=text, pinyin=pinyin, start=a, end=b, vowel=a + .02, notes=[dict(start=a, end=b, midi=60)])
        old = [char("路", "lu4", 1., 1.5), char("无", "wu2", 1.5, 1.64), char("为", "wei4", 1.64, 2.)]
        new = [char("鬓", "bin4", 1., 1.5), char("斑", "ban1", 1.5, 1.64), char("为", "wei4", 1.64, 2.)]
        make_room(old, new)
        self.assertEqual([(c["start"], c["end"], c.get("at")) for c in new], [(1., 1.44, [1., 1.5]), (1.44, 1.64, [1.5, 1.64]), (1.64, 2., None)])
        self.assertEqual([c["notes"][0]["start"] for c in new], [1., 1.44, 1.64])


if __name__ == "__main__":
    unittest.main()
