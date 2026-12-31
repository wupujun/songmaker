import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/resing"))
import align_core as c


def song(lines, starts, step=.5):
    chars = [dict(text=t, start=s + i * step, end=s + (i + 1) * step)
             for line, s in zip(lines, starts) for i, t in enumerate("".join(line))]
    voiced = np.zeros(2000, bool)
    for x in chars:
        voiced[round(x["start"] * 100):round(x["end"] * 100)] = True
    notes = [[dict(x, midi=60)] for x in chars]
    return chars, notes, voiced


class AlignCoreTests(unittest.TestCase):
    def setUp(self):
        self.lines = [["山雨", "归来"], ["等风停"], ["山雨", "归来"]]
        self.chars, self.notes, self.voiced = song(self.lines, [1, 5, 10])

    def check(self, chars=None, notes=None, voiced=None):
        v = self.voiced if voiced is None else voiced
        return {p["kind"] for p in c.validate(self.lines, chars or self.chars, notes or self.notes, v, .01, 20)}

    def test_lines(self):
        self.assertEqual(c.lyric_lines("[Verse 1]\n山雨 归来\n\n[Solo]\n等风停！"), [["山雨", "归来"], ["等风停"]])
        with self.assertRaises(ValueError):
            c.lyric_lines("山雨 baby")

    def test_sound_outside_the_lyrics(self):
        text = "啦~啦~啦\n山雨 归来\n啦啦 等风停\n[原声]"
        self.assertEqual(c.sung_lines(text.replace("~", "")), ([["山雨", "归来"], ["等风停"]], {0, 4, 7}))
        self.assertEqual(c.sung_lines("[Verse]\n山雨"), ([["山雨"]], set()))
        k = dict(start=0, end=10, onsets=5, la=0)
        self.assertTrue(c.wordless(k))
        self.assertFalse(c.wordless(k | dict(onsets=15)))
        self.assertTrue(c.wordless(k | dict(onsets=15, la=12)))

    def test_kept_passage_is_not_a_missing_line(self):
        voiced = self.voiced.copy()
        voiced[1500:1800] = True
        self.assertIn("漏唱段", self.check(voiced=voiced))
        found = c.validate(self.lines, self.chars, self.notes, voiced, .01, 20, kept=[dict(start=15, end=18)])
        self.assertEqual(found, [])

    def test_boundaries_beside_a_stretched_phrase(self):
        self.assertEqual(c.beside(self.lines, self.chars, [dict(kind="漏词", char=3)]), {2, 4})
        self.assertEqual(c.beside(self.lines, self.chars, [dict(kind="漏唱段", start=8.)]), {7})

    def test_viterbi_skips_unused_silence(self):
        emit = np.full((9, 5), -9.)
        for t, s in enumerate([0, 0, 1, 1, 3, 3, 3, 4, 4]):
            emit[t, s] = 0
        first, last = c.viterbi(emit, [1, 0, 1, 0, 1])
        self.assertEqual(first.tolist(), [0, 2, -1, 4, 7])
        self.assertEqual(last.tolist(), [2, 4, -1, 7, 9])

    def test_viterbi_minimum_duration(self):
        emit = np.zeros((8, 4))
        emit[:, 3] = 1  # greedy would leave the first unit after one frame
        first, last = c.viterbi(emit, [0] * 4, inner=[0, 1, 1, 0])
        self.assertEqual((first[0], last[2]), (0, 3))

    def test_viterbi_too_short(self):
        with self.assertRaises(ValueError):
            c.viterbi(np.zeros((2, 3)), [0, 0, 0])

    def test_split_notes(self):
        chars = [dict(start=0, end=1), dict(start=1, end=2)]
        notes = [dict(start=0, end=1.5, midi=60), dict(start=1.5, end=2, midi=62)]
        got = c.split_notes(chars, notes)
        self.assertEqual([[n["midi"] for n in r] for r in got], [[60], [60, 62]])

    def test_jianpu(self):
        self.assertEqual([c.jianpu(m) for m in (60, 67, 72, 59)], ["1", "5", "1'", "7,"])

    def test_good(self):
        self.assertEqual(self.check(), set())

    def test_shift_is_caught(self):
        moved = [dict(x, start=x["start"] + 1.2, end=x["end"] + 1.2) for x in self.chars]
        self.assertTrue({"无人声", "漏唱段"} <= self.check(moved))

    def test_missing_note_order_count(self):
        self.assertIn("音符覆盖", self.check(notes=[[]] + self.notes[1:]))
        self.assertIn("字数或字序", self.check(self.chars[:-1]))
        swapped = [dict(x) for x in self.chars]
        swapped[1].update(start=.5, end=1)
        self.assertIn("句序", self.check(swapped))

    def test_note_hole_inside_character(self):
        notes = [list(r) for r in self.notes]
        x = self.chars[2]
        notes[2] = [dict(x, end=x["start"] + .1, midi=60), dict(x, start=x["end"] - .1, midi=62)]
        self.assertEqual(self.check(notes=notes), {"音符缺口"})

    def test_missing_or_wrong_words(self):
        chars = [dict(x, score=.15, extra=1) for x in self.chars]
        self.assertEqual(self.check(chars), set())
        chars[2]["extra"] = 5
        for x in chars[4:7]:
            x["score"] = .015
        self.assertEqual(self.check(chars), {"漏词", "歌词不符"})

    def test_pitch_mismatch(self):
        notes = [[dict(r[0], sung=63.)] for r in self.notes]
        self.assertIn("音高不符", self.check(notes=notes))

    def test_repair_from_repeats(self):
        chars = [dict(x) for x in self.chars]
        chars[8].update(start=10.95, end=11)
        chars[7]["end"] = 10.95
        got, lines = c.repair_from_repeats(self.lines, chars, {8})
        self.assertEqual((got[8]["start"], got[7]["end"], lines), (10.5, 10.5, {2}))
        self.assertEqual(chars[8]["start"], 10.95)
        self.assertEqual(c.repair_from_repeats(self.lines, chars, {5})[1], set())

    def test_repeat_mismatch(self):
        chars = [dict(x) for x in self.chars]
        for k, i in enumerate(range(7, 11)):
            chars[i].update(start=10 + k * 1.2, end=10 + (k + 1) * 1.2)
        self.assertIn("重复句不一致", self.check(chars))


class SalvageTests(unittest.TestCase):
    lines = [["春风"], ["秋月"], ["冬雪"], ["夏雨"]]

    def chars(self):
        return [dict(text=t, start=float(i), end=i + 1.) for i, t in enumerate("春风秋月冬雪夏雨")]

    def test_a_bad_line_keeps_the_original_voice(self):
        def check(lines, chars, notes, kept):
            return [dict(kind="歌词不符", line=lines.index(["秋月"]), detail="")] if ["秋月"] in lines else []
        lines, chars, notes, kept, bad = c.salvage(self.lines, self.chars(), list("abcdefgh"),
                                                      [dict(before=6, start=6., end=6.)], check)
        self.assertEqual((lines, "".join(notes), bad), ([["春风"], ["冬雪"], ["夏雨"]], "abefgh", []))
        self.assertEqual([(k["before"], k["start"], k["end"]) for k in kept], [(2, 2., 4.), (4, 6., 6.)])

    def test_mostly_wrong_words_are_rejected_as_a_whole(self):
        def check(lines, chars, notes, kept):
            return [dict(kind="歌词不符", line=n, detail="") for n in range(len(lines)) if lines[n] != ["春风"]]
        lines, *_, bad = c.salvage(self.lines, self.chars(), list("abcdefgh"), [], check)
        self.assertEqual((len(lines), len(bad)), (4, 3))

    def test_faint_sound_is_no_missing_lyric(self):
        k = dict(start=0., end=5., onsets=9, la=0)
        self.assertFalse(c.wordless(k))
        self.assertTrue(c.wordless(k | dict(level=-10.)))


if __name__ == "__main__":
    unittest.main()
