import json
import re
import unittest

from songstudio import rewrite, tianci

try:
    tianci._pypinyin()
    READY = True
except ImportError:
    READY = False


def song(text, gap=()):
    """A timeline in which every last character of a phrase is long and high."""
    lines, t = [], 0.
    for n, p in enumerate(text.split()):
        t += 5 if n in gap else 0
        chars = []
        for i, c in enumerate(p):
            d, m = (1., 70) if i == len(p) - 1 else (.3, 60)
            chars.append(dict(text=c, start=t, end=t + d, notes=[dict(start=t, end=t + d, midi=m)]))
            t += d
        lines.append(dict(text=p, chars=chars))
    return dict(lines=lines)


@unittest.skipUnless(READY, "需要 pypinyin")
class TianciTests(unittest.TestCase):
    text = "山高路远\n水长天阔\n风轻云淡\n月落星沉"

    def test_open_vowels_and_tones(self):
        row = [(.3, 60), (.3, 60), (.3, 60), (1., 70)]
        self.assertGreater(tianci.singable("清早出航", ([4], []), row)[0], tianci.singable("清早出去", ([4], []), row)[0])
        up = [(.3, 60), (.3, 67)]
        self.assertEqual((tianci.singable("水天", (), up)[1], tianci.singable("天水", (), up)[1]), (1., 0.))

    def test_copying(self):
        known = tianci.grams(["山高路远"])
        self.assertEqual((tianci.copied("看山高路", "月落星沉", known), tianci.copied("海阔天空", "月落星沉", known)), (1., 0.))

    def test_marks_and_stanzas(self):
        parts, s = self.text.split(), song(self.text, gap=(2,))
        self.assertEqual(tianci.marks(tianci.melody(parts, s))[0], ([4], [4]))
        self.assertEqual(tianci.stanzas(parts, s), [0, 0, 1, 1])
        self.assertIsNone(tianci.melody(["别的"], s))

    def test_rhyming_characters(self):
        chars = tianci.rhyming("江阳")
        self.assertIn("光", chars)
        self.assertNotIn("山", chars)

    def fake(self, seen, broken=False):
        def ask(prompt, grammar, tokens, temperature):
            seen.append((prompt, grammar))
            if "先不写歌词" in prompt:
                return "用江阳韵。两个人在车站分别。"
            if "挑出最多" in prompt:
                return "[1]"
            if "每题选出" in prompt:
                return "[1]"
            if broken:
                return "[]"
            rows = re.findall(r'(\d+)字(\w*)：" ((?:han ?)*)(end)?', grammar)
            return json.dumps([f"{n}字{t}：" + "天" * (int(n) - bool(e)) + ("光" if e else "") for n, t, _, e in rows], ensure_ascii=False)
        return ask

    def test_write_keeps_the_layout(self):
        text, seen = "[Verse] 山高路远，水长天阔\n[~啦啦]\n风轻云淡\n山高路远，水长天阔", []
        out = tianci.write(text, "", song("山高路远 水长天阔 风轻云淡 山高路远 水长天阔"), self.fake(seen))
        self.assertTrue(rewrite.same_layout(text, out))
        self.assertEqual(out.splitlines()[0][8:], out.splitlines()[3])
        self.assertNotIn("山高路远", seen[1][0])  # drafts do not see the old words
        self.assertIn("长音第 4 字", seen[1][0])
        self.assertTrue(out.splitlines()[2].endswith("光"))

    def test_nothing_usable(self):
        with self.assertRaises(ValueError):
            tianci.write(self.text, "", None, self.fake([], broken=True))


if __name__ == "__main__":
    unittest.main()
