import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess, wave, shutil
from songstudio import voice

class VoiceTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which(voice.FFMPEG), "requires ffmpeg")
    def test_profiles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "my_voice.wav"
            subprocess.run([voice.FFMPEG,"-loglevel","error","-f","lavfi","-i","sine=440:d=3",str(old)],check=True)
            with patch.multiple(voice,VOICE_DIR=root,VOICE_FILE=old):
                self.assertEqual(voice.select()[0],"legacy")
                voice.manage("add", name="one",audio=old)
                key, _, ref = voice.select()
                self.assertNotEqual(ref.read_bytes(),old.read_bytes())
                with wave.open(str(ref)) as w:
                    self.assertAlmostEqual(w.getnframes()/w.getframerate(),3,places=2)
                voice.manage("add", name="two",audio=old)
                self.assertEqual(voice.select()[1],"two")
                voice.select(key)
                self.assertEqual(voice.catalog()["current"],key)
                voice.manage("rename",key,"renamed")
                self.assertEqual(voice.select()[1],"renamed")
                with self.assertRaises(ValueError):
                    voice.manage("add",name="two",audio=old)
                voice.manage("archive",key)
                self.assertNotIn(key,voice.catalog()["items"])
                self.assertTrue(ref.is_file())
                with self.assertRaises(ValueError):
                    voice.select(key)
