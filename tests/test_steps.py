import json
import tempfile
import unittest
from pathlib import Path

from songstudio import resinger, shelf


class Steps(unittest.TestCase):
    def features(self, folder, layered):
        f = Path(folder) / "features.json"
        f.write_text(json.dumps(dict(vocals="v.wav", backing="b.wav", song=dict(lines=[], kept=[]), curve=dict(f0=[], db=[]))))
        (Path(folder) / "layers.json").write_text(json.dumps(dict(layered=layered)))
        return f

    def test_a_step_cannot_be_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.features(d, .01)
            for left in (dict(listen=False), dict(finish=False)):
                with self.assertRaisesRegex(ValueError, "不能这样唱"):
                    resinger.sing(f, Path(d) / "out", words="春天", **left)
            self.assertFalse((Path(d) / "out").exists())

    def test_several_voices_are_refused(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "几层人声"):
            resinger.sing(self.features(d, .1), Path(d) / "out", words="春天")

    def test_library_wants_every_step(self):
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.json"
            take.write_text(json.dumps(dict(left_out=["没有做“没唱清就重唱”。"])))
            with self.assertRaisesRegex(ValueError, "没唱清就重唱.*没有打分"):
                shelf.add(d, "歌", "词")
            take.write_text("{}")
            with self.assertRaisesRegex(ValueError, "没有记下"):
                shelf.add(d, "歌", "词")
