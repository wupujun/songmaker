from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase,skipUnless
from unittest.mock import patch
try:
    import gradio
except ImportError:
    gradio=None

@skipUnless(gradio,"Studio environment")
class Alignment(TestCase):
    def test_strength(self):
        from songstudio import reference
        sample=dict(ace=dict(bpm=112,duration=261),codes="dummy")
        with patch.object(reference,"read",return_value=sample):
            self.assertEqual(reference.options("key",112,261,True)["audio_cover_strength"],1.)
            self.assertEqual(reference.options("key",112,261,True,.37)["audio_cover_strength"],.37)
            self.assertNotIn("audio_codes",reference.options("key",112,261,True,0))
    def test_onsets(self):
        from songstudio.phrasing import align,envelope,onsets
        import numpy as np
        import soundfile as sf
        sr=44100
        with TemporaryDirectory() as d:
            src,ref,out=[Path(d)/(n+".wav") for n in ("src","ref","out")]
            for p,offset in [(src,.19),(ref,0)]:
                t=np.arange(5*sr)/sr
                x=np.where(((t-offset)%2>1)&((t-offset)%2<1.6),.35*np.sin(t*440*6.283),0)
                sf.write(p,np.stack([x,x],axis=1),sr)
            for level in (0.5,1):
                _,info=align(src,ref,[(1,"one"),(3,"two")],level,out)
                self.assertEqual(info["matched"],2)
                a=onsets(envelope(out),[1,3])
                self.assertAlmostEqual(a[0],1+.19*(1-level),delta=.06)
                self.assertAlmostEqual(a[1],3+.19*(1-level),delta=.06)
                self.assertEqual(sf.info(out).frames,5*sr)
