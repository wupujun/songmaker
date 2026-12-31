from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from songstudio import library, records, revisions


class TestRevisions(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library, "LIBRARY_DIR", root / "lib"))
        self.enterContext(patch.object(library, "STEMS_DIR", root / "stems"))
        self.source = root / "source.mp3"
        self.source.write_bytes(b"old")
        self.song = records.publish(self.source, root / "lib" / "same.mp3", bpm=95)
        records.save_lrc(self.song, "[00:03]original")
        self.token = revisions.revision(self.song)
        self.source.write_bytes(b"new")

    def test_backup(self):
        revisions.replace(self.token, self.source, bpm=99)
        old, = library.LIBRARY_DIR.glob("_历史版本/*/same.mp3")
        self.assertEqual(old.read_bytes(), b"old")
        self.assertEqual(records.read(old)["bpm"], 95)
        self.assertEqual(records.lrc(old), "[00:03]original")
        self.assertEqual(records.lrc(self.song), "")
        self.assertEqual(records.read(self.song)["bpm"], 99)
        self.assertEqual(library.files(), [self.song])

    def test_changed_lyrics(self):
        records.save_lrc(self.song, "[00:04]corrected")
        with self.assertRaises(ValueError):
            revisions.replace(self.token, self.source)
        self.assertEqual(self.song.read_bytes(), b"old")

    def test_rollback(self):
        move = library.move_bundle
        def failing_move(src, dst):
            if src.parent.name.startswith(".render-"):
                raise OSError("locked")
            move(src, dst)
        with patch.object(library, "move_bundle", failing_move), self.assertRaises(OSError):
            revisions.replace(self.token, self.source)
        self.assertEqual(self.song.read_bytes(), b"old")
        self.assertEqual(records.lrc(self.song), "[00:03]original")
