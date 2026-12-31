import unittest
from songstudio import voice_style as vs

SONG = dict(gender="female", range=[57, 63, 70], bpm=112, keyscale="C major", timesignature="4",
            caption="A sentimental Mandopop ballad with piano and a clear female lead vocal. A strummed acoustic guitar joins. A full rock-style band enters late.")


class VoiceStyleTest(unittest.TestCase):
    def test_original_style_fills_what_the_user_left_open(self):
        cap, bpm, options, told = vs.combine(SONG, "lo-fi folk with a male vocal", 78, "写一首关于车站重逢的歌，有点伤感")
        self.assertIn("Mandopop ballad", cap)
        self.assertIn("sentimental", cap)
        self.assertNotIn("lo-fi", cap)
        self.assertEqual((bpm, options["keyscale"], options["timesignature"]), (112, "C major", "4"))
        self.assertFalse(options["use_cot_caption"])
        self.assertIn("原曲", told)

    def test_wish_of_the_user_leads_when_styles_go_together(self):
        cap, bpm, options, _ = vs.combine(SONG, "warm acoustic folk", 80, "一首民谣")
        self.assertLess(cap.index("folk"), cap.index("Mandopop"))
        self.assertEqual(bpm, 96)
        self.assertNotIn("keyscale", options)

    def test_clash_is_told_and_settled_by_the_choice(self):
        with self.assertRaises(vs.Clash):
            vs.combine(SONG, "heavy metal", 160, "重金属摇滚")
        mine = vs.combine(SONG, "heavy metal", 160, "重金属摇滚", vs.MINE)
        self.assertNotIn("Mandopop", mine[0])
        self.assertEqual(mine[1], 160)
        self.assertNotIn("metal", vs.combine(SONG, "heavy metal", 160, "重金属摇滚", vs.SONG)[0])
        both = vs.combine(SONG, "heavy metal", 160, "重金属摇滚", vs.MIX)[0]
        self.assertTrue("metal" in both and "Mandopop" in both)

    def test_singer_follows_the_voice_and_the_speed_follows_the_wish(self):
        cap, bpm, _, told = vs.combine(SONG, "pop with a male lead vocal", 140, "男声唱的快歌")
        self.assertTrue(cap.startswith("Solo female lead vocal"))
        self.assertNotRegex(cap, r"\bmale\b")
        self.assertEqual(bpm, 140)
        self.assertIn("男声", told)

    def test_own_recording_and_edited_style(self):
        cap, bpm, options, _ = vs.combine(dict(gender="male", range=[45, 50, 57]), "soft pop, female vocal", 90, "春天")
        self.assertEqual(bpm, 90)
        self.assertNotIn("female", cap)
        self.assertIn("guzheng", vs.combine(SONG, "x", 90, "春天", taste="slow guzheng piece")[0])
        self.assertNotIn("Mandopop", vs.combine(SONG, "folk", 90, "春天", vs.OFF)[0])

    def test_line_in_the_prompt_box(self):
        one, two = vs.line("晚风 - 某歌手(live)", SONG), vs.line("我的声音", dict(gender="male"))
        self.assertIn("华语流行、抒情慢歌、钢琴、木吉他", one)
        self.assertIn("112 BPM；C 大调", one)
        text, last = vs.refill("车站重逢", "", one)
        self.assertEqual(vs.split(text), ("车站重逢", one))
        other, last = vs.refill(text, last, two)
        self.assertEqual(other, "车站重逢\n" + two)
        self.assertEqual(vs.refill(other, last, ""), ("车站重逢", ""))
        changed = text.replace("钢琴", "古筝")
        self.assertEqual(vs.refill(changed, one, two), (changed, ""))  # a line the user changed stays

    def test_line_decides_what_is_used(self):
        name, one = "晚风", vs.line("晚风", SONG)
        self.assertEqual(vs.settle("春天\n" + one, name, SONG, vs.ASK), ("春天", vs.ASK, None))
        self.assertEqual(vs.settle("春天", name, SONG, vs.ASK), ("春天", vs.OFF, None))
        wish, mode, taste = vs.settle("春天\n原曲风格（晚风）：古筝；90 BPM", name, SONG, vs.ASK)
        cap, bpm, options, _ = vs.combine(SONG, "x", 120, wish, mode, taste)
        self.assertTrue("古筝" in cap and "Mandopop" not in cap)
        self.assertEqual(bpm, 90)
        self.assertNotIn("keyscale", options)

    def test_kind_of_singer(self):
        self.assertEqual(vs.gender("a clear male vocal", [60, 65, 70]), "male")
        self.assertEqual(vs.gender("male and female duet", [50, 65, 70]), "female")
        self.assertIsNone(vs.gender("male and female duet", [53, 59, 66]))
        self.assertEqual(vs.gender("", [40, 50, 60]), "male")
