import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch,Mock
try:
    import gradio
except ImportError:
    gradio=None

@unittest.skipUnless(gradio,"requires Studio venv")
class Designs(unittest.TestCase):
    def test_render(self):
        from songstudio import design as d
        with TemporaryDirectory() as tmp, patch.object(d,"STORE",Path(tmp)/"presets.json"):
            v=["男声","成熟","中音","温柔",70,25,50,20,45,20]
            b=[90,"4/4","民谣",54,"原声鼓","木贝斯","sparse","full",["1","9"],["5","13"],["1","5"]]
            d.save("beat","test",b)
            d.save("singer","baritone",v)
            cap,bpm,meta=d.apply("guitar",120,"baritone","test")
            self.assertEqual(bpm,90)
            self.assertIn("male",cap)
            self.assertIn("kick on 16th-note steps 1 9",cap)
            self.assertEqual(meta["beat_design"]["values"],b)
            self.assertEqual(d.apply("guitar",120,None,None),("guitar",120,{}))
            for meter,n in [("4/4",16),("6/8",12),("3/4",12),("2/4",8)]:
                b[1]=meter
                sr,data=d.sequence(*b)
                self.assertEqual(len(data),round(sr*4*n*15/90))
                self.assertTrue(data.any())
            from songstudio import ui,records
            engine=Mock()
            with patch.object(ui,"ENGINE",engine),patch.object(ui,"LIBRARY_DIR",Path(tmp)):
                path=Path(tmp)/"fake.mp3"
                path.write_bytes(b"demo")
                engine.preview.return_value=engine.generate.return_value=dict(path=str(path),seed=42)
                args=("q","中文","guitar","唱歌",120,30,"q","test","zh",42)
                list(ui.do_preview(*args,vocal="baritone",beat="test"))
                list(ui.create_song(*args,False,0,None,vocal="baritone",beat="test"))
                for fn in (engine.preview,engine.generate):
                    self.assertEqual(fn.call_args.args[:3],(cap,"唱歌",90))
                self.assertEqual(records.read(path)["base_caption"],"guitar")
