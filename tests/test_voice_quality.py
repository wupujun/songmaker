import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "resing"))
try:
    from voice_quality import best_prompt, clean
except ImportError:
    best_prompt = None


@unittest.skipUnless(best_prompt, "librosa is not installed")
class VoiceQualityTests(unittest.TestCase):
    def test_noise_lowers_cleanliness(self):
        t = np.arange(48000) / 24000
        tone = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 6))
        noise = np.random.default_rng(0).normal(size=len(t))
        self.assertGreater(clean(tone + .05 * noise, 24000), clean(tone + .5 * noise, 24000) + 5)
        self.assertEqual(clean(np.zeros(48000), 24000), 0)

    def test_prompt_prefers_typical_and_clean(self):
        self.assertEqual(best_prompt([(.83, 11.6), (.86, 20.3), (.91, 20.2)], 17.9), 2)
        self.assertEqual(best_prompt([(.91, 8.), (.88, 18.)], 18.), 1)


if __name__ == "__main__":
    unittest.main()
