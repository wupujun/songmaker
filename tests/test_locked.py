import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from songstudio import phrasing,ui

class LockedVoiceTest(unittest.TestCase):
    def test_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,donor,out=[Path(tmp)/(n+".wav") for n in ("src","donor","out")]
            x=np.zeros((250133,2),dtype=np.float32)
            points=[333,219997,220003,245777]
            x[points]=.8
            sf.write(src,x,44100,subtype="FLOAT")
            sf.write(donor,.1*np.sin(np.arange(48000)*.2),48000)
            info=phrasing.locked_voice(src,donor,out)
            y,r=sf.read(out)
            self.assertEqual((r,len(y)),(44100,len(x)))
            self.assertEqual(info["mode"],"source_clock")
            np.testing.assert_array_equal(np.flatnonzero(abs(y[:,0])>.5),points)
            self.assertFalse(np.any(y[1000:210000]))
            self.assertLess(info["max_frame_norm_error"],1e-4)

    @patch.object(ui.songref,"read",return_value={"ace":{"lyrics":"原词"}})
    def test_changed_text(self,_):
        with self.assertRaisesRegex(ui.gr.Error,"仅适用于原词"):
            next(ui.do_full("","中文","pop","改词",112,261,None,"title","zh",None,False,0,ref="k",follow=True,alignment=1.0))
