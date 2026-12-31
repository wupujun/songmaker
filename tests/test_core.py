"""不需要显卡的单元测试：python3 -m unittest discover -s tests -v"""
import tempfile
import unittest
from pathlib import Path

from songstudio import gpu, library, lyricist, templates as tp
from songstudio.util import clean_title

POEM = "用这首诗写一首古风歌曲： 《璇玑图》锦字无凭空寄月，回文何意八千诗。璇玑索句来新解，一曲铃声唤旧时。"


class TestText(unittest.TestCase):
    def test_extract_lines_poem(self):
        self.assertEqual(lyricist.extract_lines(POEM), ["锦字无凭空寄月", "回文何意八千诗", "璇玑索句来新解", "一曲铃声唤旧时"])

    def test_extract_lines_theme_only(self):
        self.assertEqual(lyricist.extract_lines("一首关于冬夜回家路上的温暖民谣，木吉他，温柔女声"), [])

    def test_make_title(self):
        self.assertEqual(lyricist.make_title(POEM), "璇玑图")
        self.assertEqual(lyricist.make_title("帮我写一首关于周末早晨在阳台浇花的轻快歌"), "周末早晨在阳台浇花")
        self.assertEqual(lyricist.make_title("毕业季"), "毕业季")

    def test_clean_title(self):
        self.assertEqual(clean_title('夏日/海边：“晚风”'), "夏日 海边 晚风")
        self.assertEqual(clean_title(""), "")

    def test_assemble_given_keeps_original(self):
        given = lyricist.extract_lines(POEM)
        out = lyricist.assemble_given(given, {"verse1": ["a", "b"], "prechorus": ["c"], "verse2": ["d"], "bridge": ["e"]}, 180)
        self.assertEqual(out.count("锦字无凭空寄月"), 3)
        self.assertIn("[Bridge]\ne", out)

    def test_detect_lang(self):
        self.assertEqual(tp.detect_lang("生成一首LCD System 类似的英文歌"), "en")
        self.assertEqual(tp.detect_lang("一首温暖民谣"), "zh")
        self.assertEqual(tp.detect_lang("a sad country song"), "en")
        self.assertEqual(tp.detect_lang("写一首中文说唱 about city life"), "zh")

    def test_templates(self):
        self.assertEqual(len(tp.NAMES), 10)
        for n in tp.NAMES:
            cap, lyr, bpm, dur, lang = tp.template_fields(n)
            self.assertTrue(cap and lyr and bpm and lang in ("zh", "en"))
            self.assertIn(tp.FILE[n], tp.PROMPTS)
        self.assertEqual(tp.template_label("🎸 中文 · 民谣"), "民谣")
        self.assertTrue(tp.tpl_prompt("🪩 English · Dance-Punk 电子", "自动").startswith("A dance-punk"))
        self.assertTrue(tp.tpl_prompt("🪩 English · Dance-Punk 电子", "中文").startswith("一首"))

    def test_chorus_excerpt(self):
        lyr = tp.template_fields(tp.NAMES[0])[1]
        ex = tp.chorus_excerpt(lyr)
        self.assertTrue(ex.startswith("[Chorus]"))
        self.assertLessEqual(len(ex.splitlines()), 9)


class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.stems = Path(tempfile.mkdtemp())
        library.STEMS_DIR = self.stems
        for n in ["璇玑图-1218-135342", "璇玑图-1218-135342-我的声音", "民谣-1218-120103"]:
            (self.tmp / f"{n}.mp3").write_bytes(b"x")
        (self.stems / "璇玑图-1218-135342").mkdir()

    def test_parse(self):
        self.assertEqual(library.parse("璇玑图-1218-135342-我的声音"),
                         {"title": "璇玑图", "stamp": "-1218-135342", "kind": "我的声音"})
        self.assertEqual(library.parse("Dance-Punk电子-1218-122700")["title"], "Dance-Punk电子")
        self.assertEqual(library.parse("随便的名字")["kind"], None)

    def test_rename_with_siblings(self):
        done = library.rename(self.tmp / "璇玑图-1218-135342.mp3", "回文锦书")
        self.assertEqual(sorted(b for _, b in done), ["回文锦书-1218-135342-我的声音.mp3", "回文锦书-1218-135342.mp3"])
        self.assertTrue((self.stems / "回文锦书-1218-135342").is_dir())
        self.assertTrue((self.tmp / "民谣-1218-120103.mp3").exists())

    def test_rename_single_and_conflict(self):
        library.rename(self.tmp / "璇玑图-1218-135342.mp3", "A", with_siblings=False)
        self.assertTrue((self.tmp / "璇玑图-1218-135342-我的声音.mp3").exists())
        (self.tmp / "B-1218-120103.mp3").write_bytes(b"x")
        with self.assertRaises(ValueError):
            library.rename(self.tmp / "民谣-1218-120103.mp3", "B")
        with self.assertRaises(ValueError):
            library.rename(self.tmp / "民谣-1218-120103.mp3", "///")

    def test_delete_moves_to_trash(self):
        dst = library.delete(self.tmp / "民谣-1218-120103.mp3")
        self.assertEqual(dst.parent.name, "_已删除")
        self.assertFalse((self.tmp / "民谣-1218-120103.mp3").exists())
        self.assertEqual([p.name for p in library.files(self.tmp)].count("民谣-1218-120103.mp3"), 0)


class TestGpuPlan(unittest.TestCase):
    def test_lm_on_faster_card(self):
        g = [{"index": 0, "name": "5070", "free": 11000, "total": 12000, "cc": 12.0},
             {"index": 1, "name": "3060", "free": 12000, "total": 12000, "cc": 8.6}]
        self.assertEqual(gpu.plan(g)[0], "1,0")

    def test_fallback_when_fast_card_busy(self):
        g = [{"index": 0, "name": "5070", "free": 4000, "total": 12000, "cc": 12.0},
             {"index": 1, "name": "3060", "free": 12000, "total": 12000, "cc": 8.6}]
        self.assertEqual(gpu.plan(g)[0], "1,0")
        g[0]["free"], g[1]["free"] = 11000, 3000
        self.assertEqual(gpu.plan(g)[0], "0,1")

    def test_single_gpu(self):
        self.assertEqual(gpu.plan([{"index": 0, "name": "x", "free": 1, "total": 1, "cc": 8.0}])[0], "0")


if __name__ == "__main__":
    unittest.main()
