"""接口的验收：每个第三方模型的实现都要通过同一套测试。标准见 docs/acceptance.md，方法名里的 C1 等是那里的编号。

平时只测模拟的实现。升级或替换模型后，在有显卡的机器上测 config.toml 里选用的真实现（先关掉工作室）：
    SONGMAKER_CONTRACT=real python -m unittest tests.test_contract -v
"""
import contextlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import soundfile as sf

from songstudio import config, jobs, providers, records
from songstudio.gpu import GPU_LOCK
from songstudio.providers import mock as fake
from songstudio.providers.base import STEMS, ProviderError

REAL = os.environ.get("SONGMAKER_CONTRACT") == "real"
WORDS = "[Verse]\n春风吹过山冈\n河水流向远方\n[Chorus]\n星光照着小路\n我们慢慢回家"
SLOW = "[Verse]\n清早推开一扇小窗\n看见街角亮起阳光\n风从远处慢慢吹来\n带着一点青草的香\n[Chorus]\n我们慢慢往前走\n把这首歌轻轻唱\n走过长长的小路\n心里还是很明亮"
SECONDS = 20
_made = {}


def seconds(path):
    return sf.info(str(path)).duration


def provider(kind):
    """真的作曲引擎载入很慢，整套测试只建一次。"""
    if not REAL:
        return providers.create(kind, "mock")
    if kind not in _made:
        _made[kind] = providers.create(kind)
        if kind == "music":
            _made[kind].load()
    return _made[kind]


def sample(folder):
    """参考录音。真模型认不出单音里的人声，所以先请作曲引擎唱一首慢歌，再分出人声。
    太短或唱得太快时，照谱唱的工具挑不出参考句，所以用八句、50 秒。"""
    if not REAL:
        return fake.tone(folder / "voice.wav", 5, 262)
    if "sample" not in _made:
        music, keep = provider("music"), tempfile.TemporaryDirectory()
        song = music.generate("soft pop ballad, solo female vocal, clear diction, sparse piano", SLOW, 80, 50, "zh", seed=100)["path"]
        with GPU_LOCK, music.lm_parked():
            provider("stems").separate(song, Path(keep.name) / "stems")
        wav = Path(keep.name) / "voice.wav"
        subprocess.run([fake.FFMPEG, "-v", "error", "-i", str(Path(keep.name) / "stems/vocals.mp3"), "-ac", "1", "-ar", "44100", str(wav)], check=True)
        _made.update(sample=wav, keep=keep)
    return _made["sample"]


class Contract:
    kind = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.it = provider(self.kind)
        self.song = fake.tone(self.dir / "song.mp3", 6, 220)

    def card(self):
        """调用方要先占用显卡，并让作曲引擎腾出显存。"""
        stack = contextlib.ExitStack()
        stack.enter_context(GPU_LOCK)
        if "music" in _made:
            stack.enter_context(_made["music"].lm_parked())
        return stack

    def test_C1_has_every_method(self):
        self.assertIsInstance(self.it, providers.KINDS[self.kind])
        self.assertTrue(self.it.name)

    def test_C2_tells_what_is_missing(self):
        self.assertEqual(self.it.missing(), [])


class Music(Contract, unittest.TestCase):
    kind = "music"

    def generate(self, **more):
        return self.it.generate("warm folk, acoustic guitar", WORDS, 90, SECONDS, "zh", **more)

    def test_C3_song_has_the_length_and_seed_that_were_asked_for(self):
        got = self.generate(seed=7)
        self.assertEqual(got["seed"], 7)
        self.assertAlmostEqual(seconds(got["path"]), SECONDS, delta=1)

    def test_C4_song_comes_with_its_record(self):
        got = self.generate()
        self.assertIsInstance(got["seed"], int)
        about = records.read(got["path"])
        self.assertEqual({k: about[k] for k in ("schema", "lyrics", "seed", "language")}, dict(schema=1, lyrics=WORDS, seed=got["seed"], language="zh"))
        self.assertTrue(about["id"])

    def test_C5_preview_is_short(self):
        got = self.it.preview("warm folk", WORDS, 90, "zh", seed=7)
        self.assertAlmostEqual(seconds(got["path"]), config.CFG["generation"]["preview_seconds"], delta=1)

    def test_C6_cancel_stops_and_frees_the_card(self):
        with self.assertRaises(jobs.Cancelled), jobs.start("测试"):
            jobs.cancel()
            self.generate()
        self.assertFalse(GPU_LOCK.locked())

    def test_C7_a_song_can_be_described(self):
        got = self.generate(seed=7)
        with GPU_LOCK:
            codes = self.it.encode(got["path"])
            self.assertTrue(codes)
            about = self.it.describe(codes)
        self.assertTrue(about["success"])
        self.assertLessEqual({"caption", "bpm", "duration", "keyscale", "language", "timesignature", "lyrics"}, set(about))


class Voice(Contract, unittest.TestCase):
    kind = "voice"

    def song_with_singing(self):
        return provider("music").generate("a cappella, solo vocal", WORDS, 90, SECONDS, "zh", seed=7)["path"] if REAL else self.song

    def test_C8_song_keeps_its_length(self):
        song, voice, out = self.song_with_singing(), sample(self.dir), self.dir / "out.mp3"
        with self.card():
            self.it.convert(song, voice, out, 2)
        self.assertAlmostEqual(seconds(out), seconds(song), delta=.5)

    def test_C9_failure_is_told_and_leaves_no_file(self):
        out = self.dir / "out.mp3"
        with self.card(), self.assertRaises(ProviderError) as told:
            self.it.convert(self.song, self.dir / "没有.wav", out)
        self.assertTrue(str(told.exception))
        self.assertFalse(out.exists())


class Stems(Contract, unittest.TestCase):
    kind = "stems"

    def test_C10_four_stems_of_the_same_length(self):
        with self.card():
            self.it.separate(self.song, self.dir / "stems")
        self.assertEqual(sorted(p.name for p in (self.dir / "stems").iterdir()), sorted(f"{k}.mp3" for k in STEMS))
        for k in STEMS:
            self.assertAlmostEqual(seconds(self.dir / "stems" / f"{k}.mp3"), seconds(self.song), delta=.5)

    def test_C11_failure_is_told_and_leaves_no_folder(self):
        bad = self.dir / "bad.mp3"
        bad.write_bytes(b"x")
        with self.card(), self.assertRaises(ProviderError):
            self.it.separate(bad, self.dir / "stems")
        self.assertFalse((self.dir / "stems").exists())


class Singer(Contract, unittest.TestCase):
    kind = "singer"

    def test_C12_only_words_it_can_sing(self):
        self.assertTrue(self.it.usable(WORDS))
        self.assertFalse(self.it.usable("[Verse]\nhello world"))

    def test_C13_sings_the_guide_that_was_composed(self):
        music, voice = provider("music"), sample(self.dir)
        make = lambda n: music.generate("solo vocal, soft piano", WORDS, 90, SECONDS, "zh")
        told = []
        got = self.it.sing(make, WORDS, "contract-test", voice, 60, self.card, 2, False, told.append)
        self.assertAlmostEqual(seconds(got["mix"]), seconds(got["made"]["path"]), delta=1)
        self.assertIsInstance(got["lost"], list)
        self.assertTrue(told)


class Choosing(unittest.TestCase):
    def test_C14_own_implementation_needs_no_change_elsewhere(self):
        name = f"{__name__}:Mine"
        with mock.patch.dict(config.CFG, providers=dict(voice=name)), mock.patch.dict(os.environ, SONGMAKER_MOCK=""):
            self.assertIsInstance(providers.get("voice"), Mine)

    def test_C15_a_wrong_choice_is_explained(self):
        with self.assertRaisesRegex(ProviderError, "seed_vc"):
            providers.create("voice", "没有这个")
        with self.assertRaisesRegex(ProviderError, "convert"):
            providers.create("voice", f"{__name__}:Half")


class Half:
    name = "half"

    def missing(self):
        return []


class Mine(Half):
    def convert(self, song, reference, out, shift=0):
        pass


if __name__ == "__main__":
    unittest.main()
