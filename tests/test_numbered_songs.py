import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from songstudio import revisions, library, records


class NumberedSongs(unittest.TestCase):
    def test_edit_numbered_copy(self):
        with TemporaryDirectory() as tmp, patch.object(library, "LIBRARY_DIR", Path(tmp)):
            base = Path(tmp)/"Sample-0101-120000.mp3"
            base.write_bytes(b"old")
            audio = Path(tmp)/"new.wav"
            audio.write_bytes(b"new")
            records.write(audio,dict(lyrics="manual",seed=18))
            self.assertEqual(revisions.publish_version(revisions.revision(base),audio),"Sample (2)")
            version, = [p for p in library.files() if p!=base]
            self.assertEqual(records.read(version)["lyrics"],"manual")
            self.assertEqual(revisions.publish_version(revisions.revision(version),audio),"Sample (3)")
            self.assertEqual(base.read_bytes(),b"old")
