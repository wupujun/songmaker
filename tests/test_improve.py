"""Choosing what to sing again and what to keep, without models."""
import unittest

from songstudio import improve as I


def s(lines, real=.8):
    return dict(lines=lines, real=real, mean=sum(lines) / len(lines), total=.7)


class ImproveTest(unittest.TestCase):
    def test_weak_syllables_do_not_cost(self):
        row = dict(points=dict(total=[.8] * 100), words=dict(doubt=[dict(line=0, char=1), *(dict(line=1, char=c) for c in range(6))]))
        a, b = I.line_scores(row, [[0, 4], [5, 9]], [6, 6])
        self.assertEqual(a, .8)
        self.assertLess(b, .4)

    def test_marked_lines_come_along(self):
        self.assertEqual(I.weak([.9, .5, .95, .6, .7], marked=[2]), [1, 2, 3, 4])
        self.assertFalse(I.passed(s([.95, .95]), marked=[1]))
        self.assertTrue(I.passed(s([.95, .95])))

    def test_passages_of_lines(self):
        parts = [dict(index="0", core=[0, 10]), dict(index="1", core=[10, 20])]
        self.assertEqual(I.passages(parts, [[1, 4], [5, 9], [11, 19]], [1]), {"0": [0, 1]})

    def test_a_better_way_must_not_hurt(self):
        now, parts = s([.6, .9]), {"0": [0, 1]}
        self.assertEqual(I.choose(parts, now, [s([.7, .9]), s([.8, .9])], [0]), {"0": 1})
        self.assertEqual(I.choose(parts, now, [s([.9, .7])], [0]), {})  # the neighbour gets worse
        self.assertEqual(I.choose(parts, now, [s([.9, .9], real=.7)], [0]), {})  # sounds less like a person
        self.assertEqual(I.choose(parts, now, [s([.605, .9])], [0]), {})  # not worth it


if __name__ == "__main__":
    unittest.main()
