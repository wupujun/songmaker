import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
from sung_order import sung  # noqa: E402

SONG = ["The river runs below the town", "A paper boat is sailing", "Hold the lantern high", "We are going home tonight"]


class SungOrder(unittest.TestCase):
    def test_repeats_the_published_text_leaves_out(self):
        heard = "The river runs below the town. A paper boat is sailing, a paper boat is sailing. Hold the lantern high. We are going home tonight."
        self.assertEqual(sung(heard, SONG), ([SONG[0], SONG[1], SONG[1], SONG[2], SONG[3]], []))

    def test_misheard_words_still_find_their_line(self):
        heard = "The rivers run below a town. A paper boat is sailing. Hold the lantern I. We are going home tonight."
        self.assertEqual(sung(heard, SONG)[0], SONG)

    def test_a_line_heard_badly_is_known_by_its_neighbours(self):
        heard = "The river runs below the town. Hay per vote his tailing. Hold the lantern high. We are going home tonight."
        self.assertEqual(sung(heard, SONG)[0], SONG)

    def test_three_misheard_words_between_two_known_lines(self):
        heard = "The river runs below the town. A paper boat is sailing. On the lantern. We are going home tonight."
        self.assertEqual(sung(heard, SONG)[0], SONG)
        self.assertEqual(sung("The river runs below the town. Oh dear me. We are going home tonight.", SONG)[0], [SONG[0], SONG[3]])

    def test_a_scrap_is_reported_and_not_sung(self):
        heard = "The river runs below the town. Hmm okay. A paper boat is sailing. Hold the lantern high. We are going home tonight."
        self.assertEqual(sung(heard, SONG), (SONG, ["hmm okay"]))


if __name__ == "__main__":
    unittest.main()
