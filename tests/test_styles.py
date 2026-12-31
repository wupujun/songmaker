import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

class StyleTests(unittest.TestCase):
    def test_save_recall(self):
        try:
            import gradio as gr
        except ImportError:
            self.skipTest("use Studio venv")
        from songstudio import ui,design,templates as tp
        with TemporaryDirectory() as d, patch.object(design,'STORE',Path(d)/"designs.json"):
            design.save("singer","v",["女声","成熟","中音","克制",45,5,75,60,40,25])
            design.save("beat","b",[112,"4/4","流行",50,"原声鼓","电贝斯","verse","chorus",["1"],["5"],["3"]])
            for name,voice in [(" ","v"),("定制","v"),("test",None),(tp.NAMES[0],"v")]:
                with self.assertRaises(gr.Error):
                    ui.save_style(name,voice,"b")
            out=ui.save_style(" My style ","v","b")
            self.assertEqual(out[0]["value"],"My style")
            self.assertIn("My style",ui.style_names())
            with self.assertRaises(gr.Error):
                ui.save_style("my style","v","b")
            for editing in (None,1):
                values=ui.choose_style("My style","中文",editing)
                self.assertEqual([x for i,x in enumerate(values[:9]) if i!=2],[ui.NO]*8)
                self.assertEqual([values[9]["value"],values[10]["value"],values[2]],["v","b",112])
                self.assertEqual(ui.choose_style(tp.NAMES[0],"中文",editing)[9:11],(None,None))
                self.assertEqual(ui.choose_style("定制","自动",editing)[:9],(ui.NO,)*9)
            self.assertEqual(ui.on_lang("","My style","中文","zh")[0],ui.NO)
            self.assertEqual(design.apply("folk",90,"v","b")[1],112)
            self.assertIn("My style",str(ui.build_app(None).config["components"]))
