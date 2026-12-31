import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from songstudio import library, player, records


class TestRecords(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.lib = root / "lib"
        self.enterContext(patch.object(library, "LIBRARY_DIR", self.lib))
        self.enterContext(patch.object(library, "STEMS_DIR", root / "stems"))
        self.audio = root / "temp.mp3"
        self.audio.write_bytes(b"music")
        records.write(self.audio, records.new(title="歌", seed=123, bpm=80, duration=120))
        records.save_lrc(self.audio, "[00:05.25]风\n[00:10.00]雨")
        self.song = records.publish(self.audio, self.lib / "歌-1220-100000.mp3")

    def test_version_rename(self):
        v = records.publish(self.audio, self.lib / "歌-1220-100000-我的声音.mp3", self.song, shift=-3)
        self.assertEqual(records.read(v)["parent_id"], records.read(self.song)["id"])
        library.rename(self.song, "新名")
        for path in library.files():
            self.assertEqual(records.read(path)["title"], "新名")
            self.assertEqual(records.lrc(path), records.lrc(self.audio))

    def test_mix_time(self):
        dst = records.publish(self.audio, self.lib / "mix.mp3", self.song, tempo=125)
        self.assertEqual(records.timings(records.lrc(dst))[1], (8, "雨"))
        self.assertEqual(records.read(dst)["duration"], 96)

    def test_batch(self):
        v = records.publish(self.audio, self.lib / "copy.mp3")
        names = [self.song.name, v.name]
        snapshot = library.selection(names)
        with self.assertRaises(ValueError):
            library.delete_batch(names[:1], snapshot)
        self.assertEqual(library.delete_batch(names, snapshot), 2)
        self.assertEqual(len(list((self.lib / "_已删除").iterdir())), 6)

    def test_stale(self):
        names = [self.song.name]
        snapshot = library.selection(names)
        self.song.write_bytes(b"new version")
        with self.assertRaises(ValueError):
            library.delete_batch(names, snapshot)
        with self.assertRaises(ValueError):
            library.selection(["../temp.mp3"])
        self.assertTrue(self.song.is_file())

    def test_repeat(self):
        with self.assertRaises(ValueError):
            records.publish(self.audio, self.song)
        library.delete(self.song)
        records.publish(self.audio, self.song)
        library.delete(self.song)
        self.assertEqual(len(list((self.lib / "_已删除").iterdir())), 6)

    def test_lrc(self):
        with self.assertRaises(ValueError):
            records.save_lrc(self.song, "未标时间")
        records.save_lrc(self.song, "[00:02.00][00:05.10]<script>\n[00:02.00]雨")
        html = player.render(self.song)
        self.assertNotIn("<script>", html)
        self.assertIn("重叠", html)
        self.assertIn('data-at="5.1"', html)
