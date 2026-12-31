import unittest,json,tempfile
from pathlib import Path
from unittest.mock import patch,Mock
try:
    import gradio as gr
except ImportError:
    gr=None

@unittest.skipUnless(gr,"requires Studio venv")
class ImportSong(unittest.TestCase):
    def test_import(self):
        from songstudio import ui,reference,records
        with tempfile.TemporaryDirectory() as t,patch.object(reference,"ROOT",Path(t)):
            a=dict(caption="strings",lyrics="[Verse]\n春风来  雨停了",duration=261,bpm=111,language="zh",timesignature="4",keyscale="C major")
            p=Path(t)/"song.json"
            p.write_text(json.dumps(dict(ace=a,measured=dict(bpm=112,duration=260.885),codes="<|audio_code_1|>")))
            cap,speed,_,words,duration=reference.load("song")
            self.assertEqual((speed,duration,words),(112,261,a["lyrics"]))
            args=ui.import_song("song",cap,speed,words,duration,None)
            self.assertTrue(args[-2])
            self.assertIn(words,args)
            with self.assertRaises(gr.Error):
                reference.options("song",112,180,True)
            with self.assertRaises(gr.Error):
                ui.import_song("song",cap,speed,words,duration,True)
            engine=Mock()
            audio=Path(t)/"sample.mp3"
            audio.write_bytes(b"abc")
            engine.generate.return_value=dict(path=str(audio),seed=55)
            with patch.object(ui,"ENGINE",engine),patch.object(ui,"LIBRARY_DIR",Path(t)),patch.object(ui,"_write_lyrics",side_effect=AssertionError):
                list(ui.create_song("","中文",cap,words,speed,duration,None,"测试","zh",55,False,0,None,ref="song",follow=True))
            call=engine.generate.call_args
            self.assertEqual(call.args[1:4],(words,112,261))
            self.assertEqual(call.kwargs["reference_opts"]["audio_codes"],"<|audio_code_1|>")
            self.assertEqual(call.kwargs["reference_opts"]["timesignature"],"4")
            self.assertEqual(call.kwargs["reference_opts"]["keyscale"],"C major")
            self.assertTrue(records.read(audio)["follow_rhythm"])
