import unittest
from unittest.mock import patch
class TestLabels(unittest.TestCase):
    def test_label(self):
        try:
            import gradio as gr
        except ImportError:
            self.skipTest('Studio venv')
        from songstudio import ui
        from contextlib import nullcontext
        lyrics=" [Verse]\n风起了，灯亮了  \n\n[Chorus]\n再见！"
        with patch.object(ui,"_lock",return_value=nullcontext()),patch.object(ui.ollama,"status",return_value=dict(up=True,model="local")),patch.object(ui.ollama,"chat",return_value='{"tags":["流行","深情","钢琴"]}') as chat,patch.object(ui,"_write_lyrics",side_effect=AssertionError):
            cap,src,_=ui.style_labels(lyrics)
            self.assertEqual(cap,"流行、深情、钢琴")
            self.assertIsNone(src)
            for edit in (None,True):
                self.assertEqual(next(ui._prepare("新描述","自动",cap,lyrics,72,180,src,"歌名","en",0,editing=edit))[1],lyrics)
            with self.assertRaises(gr.Error):
                ui.style_labels("[Verse]\n")
            chat.return_value='{"lyrics":"不能改词"}'
            with self.assertRaises(gr.Error):
                ui.style_labels(lyrics)
    def test_sections(self):
        try:
            import gradio as gr
        except ImportError:
            self.skipTest("Studio venv")
        from songstudio import ui
        s=" 风吹来  \r\n第二行！\r\n\r\n[Chorus]\r\n天亮了。"
        r=ui.insert_sections(s,[[1,"Verse 1"],[2,"新歌词"],[5,"Bridge"]])
        self.assertEqual(r,"[Intro]\r\n[Verse 1]\r\n"+s)
        self.assertEqual(ui.apply_sections(s,(s,r))[0],r)
        with self.assertRaises(gr.Error):
            ui.apply_sections(s+"改动",(s,r))
        self.assertEqual(ui.insert_sections(r,[[3,"Verse 1"],[7,"Chorus"]]),r)
