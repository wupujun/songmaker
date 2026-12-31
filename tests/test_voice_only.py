import unittest
import numpy as np
from songstudio.voice_only import match_clock

class TestVoiceOnly(unittest.TestCase):
    def test_clock_and_silence(self):
        a=np.zeros(44100)
        a[2200:8800]=.5
        a[22000:33000]=.3
        b=np.pad(-a*.6,(0,512))
        y,info=match_clock(a,b,44100)
        self.assertEqual(len(y),len(a))
        np.testing.assert_array_equal(np.flatnonzero(y),np.flatnonzero(a))
        self.assertLess(y[3300],0)
        self.assertGreater(info["envelope_correlation"],.98)

    def test_missing_vocal(self):
        with self.assertRaises(ValueError):
            match_clock(np.ones(44100),np.zeros(44100),44100)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            match_clock(np.ones(44100),np.ones(22050),44100)
