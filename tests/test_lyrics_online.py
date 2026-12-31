import unittest

from songstudio import lyrics_online as o


class LyricsOnlineTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(o.names("远山 - 某人.mp3"), ("远山", "某人"))
        self.assertEqual(o.names("远山(现场版) - 某人 · 1224 10:00:00"), ("远山", "某人"))
        self.assertEqual(o.names("远山？ - 某人.mp3"), ("远山", "某人"))
        self.assertEqual(o.names("Far Hills - Some-One.mp3"), ("Far Hills", "Some-One"))
        self.assertEqual(o.names("远山"), ("远山", ""))

    def test_credits_are_no_lyrics(self):
        self.assertEqual(o.tidy("远山\n作词：甲\n曲:乙\n清早推开窗\n词不达意的信", "远山"), "清早推开窗\n词不达意的信")

    def test_nearest_length_first_and_no_doubles(self):
        rows = [dict(plainLyrics="甲甲", duration=100), dict(plainLyrics="乙乙", duration=201), dict(plainLyrics="乙，乙", duration=202),
                dict(plainLyrics=None, duration=200)]
        self.assertEqual([x["words"] for x in o.search("远山 - 某人", 200, ask=lambda p: rows)], ["乙乙", "甲甲"])

    def test_other_queries_and_no_network(self):
        seen = []

        def ask(p):
            seen.append(p)
            return [dict(plainLyrics="甲甲")] if "q" in p else []
        self.assertEqual(len(o.search("远山 - 某人", ask=ask)), 1)
        self.assertEqual(len(seen), 2)

        def broken(p):
            raise OSError("断网")
        self.assertEqual(o.search("远山 - 某人", ask=broken), [])


if __name__ == "__main__":
    unittest.main()
