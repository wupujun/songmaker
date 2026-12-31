import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("layers", Path(__file__).parents[1] / "scripts/resing/layers.py")
layers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layers)


@unittest.skipUnless(importlib.util.find_spec("librosa"), "needs librosa")
class Layers(unittest.TestCase):
    def test_a_second_voice_shows(self):
        sr, t = 24000, np.arange(24000 * 3) / 24000
        voice = lambda hz: sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 9)).astype(np.float32)
        f0 = [6900.] * 150
        self.assertLess(layers.layered(voice(440), sr, f0), .02)
        self.assertGreater(layers.layered(voice(440) + .5 * voice(440 * 2 ** (-3 / 12)), sr, f0), .07)
