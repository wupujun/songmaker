import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, Mock
import numpy as np
import soundfile as sf
from songstudio import voice_bank as bank, voice, ui


class VoiceBankTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.wav=self.root/"input.wav"
        sf.write(self.wav,np.sin(np.arange(44100*5)*.03)*.4,44100)
        for obj,attr,val in [(voice,"VOICE_DIR",self.root),(voice,"VOICE_FILE",self.wav),
                             (bank,"VOICE_DIR",self.root)]:
            context=patch.object(obj,attr,val)
            context.start()
            self.addCleanup(context.stop)

    def test_extract(self):
        def fake(engine,lock,src,out):
            bank.clip(src,out)
        with patch.object(bank,"separate",side_effect=fake) as splitter:
            key,name=bank.extract(None,None,self.wav,"测试")
            self.assertEqual((key,name),bank.extract(None,None,self.wav,"重复"))
            self.assertEqual(splitter.call_count,1)
            self.assertEqual(voice.catalog()["current"],"legacy")
            self.assertTrue(voice.paths(key)[1].is_file())
            self.assertIn(("歌曲 · 测试",key),bank.choices()["choices"])
            voice.manage("archive",key)
            self.assertNotIn(("歌曲 · 测试",key),bank.choices()["choices"])

    def test_silence(self):
        sf.write(self.wav,np.zeros(44100*5),44100)
        with self.assertRaises(ValueError):
            bank.clip(self.wav,self.root/"bad.wav")

    def test_preset(self):
        engine=Mock()
        engine.generate.return_value={"path":self.wav}
        v=["男声","成熟","中音","克制",60,10,50,25,40,10]
        with patch.object(bank.design,"presets",return_value={"demo":v}),patch.object(bank,"separate",side_effect=lambda e,l,s,d:bank.clip(s,d)):
            self.assertIn(("预设 · demo","preset:demo"),bank.choices()["choices"])
            first=bank.preset(engine,None,"demo")
            self.assertTrue(first.is_file())
            self.assertEqual(first,bank.preset(engine,None,"demo"))
            engine.generate.assert_called_once()
            v[4]=0
            self.assertNotEqual(first,bank.preset(engine,None,"demo"))
            self.assertEqual(len(ui.voice_view("preset:demo")),8)

    def test_opt_in(self):
        with self.assertRaises(ui.gr.Error):
            next(ui.extract_voice(None,self.wav,False))

    def test_every_analysed_song_leaves_its_singers(self):
        song=self.root/"duet.wav"
        sf.write(song,np.sin(np.arange(8000*60)*.2)*.4,8000)
        turns=[(t,1 if t<40 else 2) for t in range(0,60,5)]
        self.assertEqual(bank.keep(song,song,turns=turns),["duet","duet 歌手2"])
        self.assertEqual(bank.keep(song,song,turns=turns),[])
        self.assertEqual(voice.catalog()["current"],"legacy")
        gone=next(k for k,v in voice.catalog()["items"].items() if v=="duet")
        voice.manage("archive",gone)
        self.assertEqual(bank.keep(song,song,turns=turns),[])  # taken off the list by the user: stays off
        self.assertIn("歌曲 · duet 歌手2",[name for name,_ in bank.choices()["choices"]])

    def test_a_guest_of_a_few_seconds_gets_no_voice(self):
        self.assertEqual(bank.keep(self.wav,self.wav,"独唱",[(t,1) for t in range(0,40,5)]+[(40,2)]),["独唱"])
