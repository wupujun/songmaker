import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import solfege  # noqa: E402


def song(*chars):
    """Each character: a list of (midi, seconds)."""
    out, t = [], 0.
    for c in chars:
        notes = []
        for m, d in c:
            notes.append(dict(start=t, end=t + d, midi=m))
            t += d
        out.append(dict(text="甲", pinyin="shu1", start=notes[0]["start"], end=notes[-1]["end"], vowel=notes[0]["start"], notes=notes))
    return dict(lines=[dict(text="甲" * len(out), start=0., end=t, chars=out)])


class Solfege(unittest.TestCase):
    def test_a_scale_in_any_key(self):
        for key in (60, 65, 70):
            s = solfege.name(song(*([(key + d, .4)] for d in (0, 2, 4, 5, 7, 9, 11, 12, 7, 4, 0))))
            self.assertEqual(s["lines"][0]["text"], "哆来咪发索拉西哆索咪哆")

    def test_every_long_note_gets_its_own_name(self):
        chars = solfege.name(song([(60, .3), (62, .3)], [(64, .3)]), key=0)["lines"][0]["chars"]
        self.assertEqual([c["text"] for c in chars], ["哆", "来", "咪"])
        self.assertEqual(chars[0]["end"], chars[1]["start"])

    def test_grace_notes_stay_with_their_neighbour(self):
        chars = solfege.name(song([(62, .06), (60, .5)]), key=0)["lines"][0]["chars"]
        self.assertEqual([(c["text"], len(c["notes"])) for c in chars], [("哆", 2)])


if __name__ == "__main__":
    unittest.main()
