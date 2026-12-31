"""songstudio/edit.py：重唱几段、换嗓音、混音。模型是假的，混音是真的。"""
import contextlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import soundfile as sf
except ImportError as exc:
    raise unittest.SkipTest(str(exc))
from songstudio import edit

SR = 44100


def tone(seconds=2., hz=300, amp=.2):
    t = np.arange(int(seconds * SR)) / SR
    return np.repeat((amp * (1 + .5 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * hz * t))[:, None], 2, 1).astype("float32")


class Sound(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("backing", "clean"):
            sf.write(self.dir / f"{name}.wav", tone(), SR)

    def loud(self, path):
        raw = subprocess.run([edit.FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-"], capture_output=True, check=True).stdout
        y = np.frombuffer(raw, "float32")
        return len(y) / SR, float(np.sqrt((y ** 2).mean()))

    def test_mix_follows_the_settings(self):
        both = self.loud(edit.mix(self.dir, dict(voice=100, backing=100)))
        less = self.loud(edit.mix(self.dir, dict(voice=100, backing=0)))
        self.assertAlmostEqual(both[1] / less[1], 2, delta=.15)
        self.assertAlmostEqual(self.loud(edit.mix(self.dir, dict(tempo=80)))[0], 2.5, delta=.2)
        sf.write(self.dir / "lead.wav", tone() * 0, SR)  # 换过嗓音就用换好的，不用原来的
        self.assertLess(self.loud(edit.mix(self.dir, dict(voice=100, backing=0)))[1], .01)
        self.assertEqual([p.name for p in self.dir.glob("*.mp3")], ["mix.mp3"])

    def test_failed_mix_keeps_the_old_one(self):
        edit.mix(self.dir, {})
        was = (self.dir / "mix.mp3").read_bytes()
        (self.dir / "backing.wav").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "混音失败"):
            edit.mix(self.dir, {})
        self.assertEqual((self.dir / "mix.mp3").read_bytes(), was)

    def test_octave(self):
        for midi, own, want in ((70, 58, -12), (50, 62, 12), (62, 60, 0)):
            (self.dir / "song.json").write_text(json.dumps(dict(lines=[dict(chars=[dict(notes=[dict(midi=midi, start=0, end=1)])])])))
            with mock.patch.object(edit.resing, "call", lambda tool, profile, out, **_: out.write_text(json.dumps(dict(midi=own)))):
                self.assertEqual(edit.octave(self.dir, "p", None)[0], want)
                (self.dir / "song.json").write_text('{"lines": []}')
                self.assertEqual(edit.octave(self.dir, "p", None), (0, 0.))

    def test_another_voice_keeps_the_time(self):
        run = subprocess.run

        def fake(cmd, **k):
            if "inference.py" not in cmd:
                return run(cmd, **k)
            out = Path(cmd[cmd.index("--output") + 1])
            out.mkdir()
            sf.write(out / "a.wav", tone(hz=500, amp=self.amp), SR)
        sf.write(self.dir / "me.wav", tone(3), SR)
        with mock.patch.object(edit.subprocess, "run", fake), mock.patch.object(edit, "freest_gpu", lambda: "0"):
            self.amp = .05
            edit.revoice(self.dir, self.dir / "me.wav", 0)
            y, _ = sf.read(self.dir / "lead.wav", always_2d=True)
            self.assertEqual(len(y), 2 * SR)
            self.assertAlmostEqual(float(np.sqrt((y ** 2).mean())), float(np.sqrt((tone() ** 2).mean())), delta=.02)  # 响度跟原来的
            self.amp = 0
            was = (self.dir / "lead.wav").read_bytes()
            with self.assertRaises(ValueError):
                edit.revoice(self.dir, self.dir / "me.wav", 0)
        self.assertEqual(((self.dir / "lead.wav").read_bytes(), (self.dir / "voice").exists()), (was, False))

    def test_sung_again_and_checked(self):
        calls = []

        def call(tool, *args, **_):
            calls.append(tool)
            if tool == "check_song":
                args[4].mkdir()
                for n in ("clean.wav", "report.json", "faults.json"):
                    (args[4] / n).write_text("new")
        with mock.patch.object(edit.resing, "call", call):
            edit.sing(self.dir, [2], 7, None, contextlib.nullcontext, lambda _: None)
        self.assertEqual((calls, (self.dir / "clean.wav").read_text(), (self.dir / "check").exists()), (["render_score", "check_song", "accept"], "new", False))


if __name__ == "__main__":
    unittest.main()
