import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = str(Path(__file__).resolve().parents[1] / "scripts/resing")
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np, "needs numpy")
class Guide(unittest.TestCase):
    def setUp(self):
        self.flaws = [dict(kind="无人声", line=0, detail=""), dict(kind="无人声", line=1, detail=""), dict(kind="句序", line=0, detail="")]
        fakes = dict(align_core=types.SimpleNamespace(validate=lambda *a, **k: self.flaws),
                     auto_timeline=types.SimpleNamespace(transcribe=None, LIMIT=21, settle=lambda aligner, lines, *more: (self.chars, [])))
        with patch.dict(sys.modules, fakes), patch.object(sys, "path", [TOOLS, *sys.path]):
            sys.modules.pop("guide_timeline", None)
            import guide_timeline
            self.guide = guide_timeline
        sys.modules.pop("guide_timeline", None)

    def test_mumbled_syllable_is_kept_in_a_sung_line_only(self):
        chars = [dict(start=i, end=i + 1) for i in range(4)]
        voiced = np.array([1, 0, 0, 0], bool)
        left = self.guide.lenient([["甲乙"], ["丙丁"]], chars, [], voiced, 1, 4)
        self.assertEqual([(p["kind"], p["line"]) for p in left], [("无人声", 1), ("句序", 0)])

    def test_missing_note_takes_the_nearest_pitch(self):
        chars = [dict(start=i, end=i + 1) for i in range(5)]
        n = lambda m: [dict(start=0, end=1, midi=m)]
        notes, _ = self.guide.fill([[], n(60), n(64), [], []], [[]] * 5, chars, [3, 2])
        self.assertEqual([x[0]["midi"] if x else None for x in notes], [60, 60, 64, None, None])

    def test_short_gap_is_sung_over_and_humming_is_cut(self):
        n = lambda a, b: dict(start=a, end=b, midi=60)
        got = self.guide.join([n(0, .3), n(.8, 1)], 0, 1.5)
        self.assertEqual([(x["start"], x["end"]) for x in got], [(0, .8), (.8, 1.5)])
        self.assertEqual(self.guide.join([n(0, .3)], 0, 5)[0]["end"], .3)
        self.chars = [dict(start=0, end=1), dict(start=1, end=22), dict(start=22, end=23), dict(start=23, end=29)]
        chars, _ = self.guide.settle(None, [["甲乙"], ["丙丁"]])
        self.assertEqual([c["end"] for c in chars], [1, 4, 23, 29])
