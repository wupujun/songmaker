import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/resing"))
import english  # noqa: E402


class Reading(unittest.TestCase):
    def syllables(self, word, known=""):
        with tempfile.TemporaryDirectory() as d:
            book = Path(d) / "dict.txt"
            book.write_text("low\tl ow\n" + known, encoding="utf-8")
            return [len(parts) for _, parts in english.read(word, book)]

    def test_a_word_no_dictionary_has_does_not_stop_the_song(self):
        for word, count in (("lantern", 2), ("brillig", 2), ("wabe", 1), ("zumble", 2), ("trysts", 1), ("snark", 1)):
            self.assertEqual(self.syllables(word), [count], word)

    def test_an_ending_on_a_known_word_keeps_its_reading(self):
        self.assertEqual(english.guess("lows", {"low": ["l", "ow"]})[:2], ["l", "ow"])


if __name__ == "__main__":
    unittest.main()
