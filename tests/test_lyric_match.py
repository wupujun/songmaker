import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/resing"))
import lyric_match as m

SAME = str.maketrans("峰阅静", "风月净")  # written differently, sung the same


def sounds(phrases):
    """Every character its own syllable, so the tests need no dictionary."""
    return ["x" + hex(ord(c.translate(SAME))) for p in phrases for c in p]


A, B, C, D = "清早推开木头窗", "山路绕过小池塘", "远处有人挑着灯", "夜色落在旧书桌"


def arrange(text, *rows):
    return m.arrange("\n".join(text), list(rows), sounds)


class LyricMatchTests(unittest.TestCase):
    def test_same_order_is_left_alone(self):
        text = [A[:3] + "，" + A[3:], "[Chorus]" + B]
        got = arrange(text, A, B)
        self.assertEqual((got["text"], got["changes"], got["notes"], got["fit"]), ("\n".join(text), [], {}, 1.))

    def test_repeats_left_out_lines_and_order(self):
        self.assertEqual(arrange([A, B, C, D], A, B, C, B, C, D)["text"].split("\n"), [A, B, C, B, C, D])
        got = arrange([A, B, C, D], A, B, D)
        self.assertEqual(got["text"].split("\n"), [A, B, D])
        self.assertIn(C, got["changes"][0])
        self.assertEqual(arrange([A, B, C, D], C, D, A, B)["text"].split("\n"), [C, D, A, B])

    def test_split_rows_and_other_sound_are_no_change(self):
        got = arrange(["啦啦 " + A, "啦啦 " + B], A, "[原声]", B, "[原声]", A)
        self.assertEqual(got["changes"], [f"这个录音里多唱了，已按实际补上：「{A}」"])

    def test_misheard_line_is_not_taken_for_other_sound(self):
        got = arrange([A, B, C, "[原声]", D], A, B[:3] + "看见一只鸟"[:4], C, D)
        self.assertEqual([x for x in got["text"].split("\n") if x != "[原声]"], [A, B, C, D])

    def test_homophones_and_wrong_characters(self):
        got = arrange(["清风明月夜", B], "清峰明阅夜", B[:5] + "大海")
        self.assertEqual(got["text"].split("\n"), ["清风明月夜", B])
        self.assertEqual(list(got["notes"]), [B])

    def test_other_song_is_not_forced(self):
        got = arrange([A, B], C, D)
        self.assertEqual((got["text"], got["changes"]), (A + "\n" + B, []))
        self.assertLess(got["fit"], .5)

    def test_unclear_passage_keeps_its_line(self):
        self.assertEqual(arrange([A, B, C], A, "[原声]", C)["text"].split("\n"), [A, B, C])
        self.assertEqual(arrange([A, B, A, C], A, B, "[原声]", C)["text"].split("\n"), [A, B, C])

    def test_marked_and_wordless_passages_stay(self):
        text = [A, "[原声]", B, "啦啦啦", C]
        self.assertEqual(arrange(text, A, D, B, "[原声]", C)["text"].split("\n"), text)

    def test_extra_words_are_only_reported(self):
        got = arrange([A, B], A, D, B)
        self.assertEqual(got["text"].split("\n"), [A, B])
        self.assertIn(D, got["changes"][0])

    def test_sounds_alike(self):
        self.assertEqual(m.apart("shan", "shan"), 0)
        self.assertLess(m.apart("shan", "san"), .5)
        self.assertLess(m.apart("ling", "lin"), .5)
        self.assertGreater(m.apart("wo", "tian"), .8)


if __name__ == "__main__":
    unittest.main()
