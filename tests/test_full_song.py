"""整首歌流程的验收：不用显卡，从请求一直做到作品库里的文件。标准见 docs/acceptance.md，W1 等是那里的编号。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from songstudio import jobs, library, providers, records, revisions, stems, voice, voice_style
from songstudio.gpu import GPU_LOCK
from songstudio.providers import mock as fake
from songstudio.workflows import full_song
from songstudio.workflows.full_song import SongRequest, SongResult
from songstudio.workflows.studio import Studio, WorkflowError

CHINESE, ENGLISH = "[Verse]\n春风吹过山冈\n河水流向远方", "[Verse]\nhello my old friend\nthe river runs home"


class FullSong(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.lib = self.dir / "library"
        self.lib.mkdir()
        for obj, name, value in [(full_song, "LIBRARY_DIR", self.lib), (library, "LIBRARY_DIR", self.lib), (full_song, "OUT_DIR", self.dir),
                                 (fake, "OUT_DIR", self.dir), (stems, "STEMS_DIR", self.dir / "stems"), (library, "STEMS_DIR", self.dir / "stems"),
                                 (voice, "VOICE_DIR", self.dir / "voice"), (voice, "VOICE_FILE", self.dir / "voice/none.wav"),
                                 (voice_style, "STORE", self.dir / "voice/styles.json")]:
            self.use(mock.patch.object(obj, name, value))
        (self.dir / "voice").mkdir()
        self.use(mock.patch.dict(os.environ, SONGMAKER_MOCK="1"))
        providers._shared.cache_clear()
        self.addCleanup(providers._shared.cache_clear)
        self.engine = providers.create("music")

    def use(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_song(self, **more):
        rows = list(full_song.run(SongRequest(**dict(dict(lyrics=CHINESE, caption="folk", title="试", seconds=6), **more)), Studio(self.engine)))
        self.assertIsInstance(rows[-1], SongResult)
        self.assertFalse(GPU_LOCK.locked())
        return rows

    def songs(self):
        return sorted(p.name for p in self.lib.iterdir())

    def test_W1_song_is_saved_with_its_record_and_lyrics(self):
        done = self.run_song(seed=7, prompt="一首民谣")[-1]
        self.assertEqual((done.title, done.seed, len(done.saved)), ("试", 7, 1))
        saved = Path(done.saved[0])
        about = records.read(saved)
        self.assertEqual((about["title"], about["prompt"], about["seed"], about["lyrics"]), ("试", "一首民谣", 7, CHINESE))
        self.assertEqual([w for _, w in records.timings(records.lrc(saved))], ["春风吹过山冈", "河水流向远方"])
        self.assertEqual(len(self.songs()), 3)

    def test_W2_foreign_words_are_composed_and_then_converted(self):
        fake.demo_voice()
        rows = self.run_song(lyrics=ENGLISH, use_voice=True, shift=2)
        self.assertEqual(len(rows[-1].saved), 2)
        self.assertTrue(any(getattr(x, "original", None) for x in rows))  # 换声时可以先听原唱
        self.assertEqual(providers.get("voice").calls[0][1]["shift"], 2)
        about = records.read(rows[-1].saved[1])
        self.assertEqual((about["voice_name"], about["shift"]), ("模拟声音", 2))

    def test_W3_chinese_words_are_sung_from_the_score(self):
        fake.demo_voice()
        done = self.run_song(use_voice=True)[-1]
        self.assertEqual(([c[0] for c in providers.get("singer").calls], providers.get("voice").calls), (["sing"], []))
        self.assertEqual((len(done.saved), records.read(done.saved[0])["sung"]), (1, "score"))

    def test_W4_new_version_leaves_the_old_one_alone(self):
        old = Path(self.run_song()[-1].saved[0])
        before = old.read_bytes(), old.with_suffix(".json").read_bytes()
        done = self.run_song(target=revisions.revision(old))[-1]
        self.assertEqual((done.title, len(done.saved)), ("试 (2)", 1))
        self.assertEqual((old.read_bytes(), old.with_suffix(".json").read_bytes()), before)
        self.assertEqual(records.read(done.saved[0])["edited_from"], old.name)

    def test_W5_new_version_of_a_mix_keeps_its_settings(self):
        first = Path(self.run_song()[-1].saved[0])
        mix = self.lib / "试-0101-000000-混音.mp3"
        settings = dict(volumes=[100, 50, 100, 100], mutes=[False] * 4, solos=[False] * 4, pitch=0, tempo=100)
        records.publish(first, mix, first, kind="混音", **settings)
        done = self.run_song(target=revisions.revision(mix))[-1]
        about = records.read(done.saved[0])
        self.assertEqual({k: about[k] for k in settings}, settings)
        self.assertEqual(about["kind"], "混音")

    def test_W6_a_failing_model_saves_nothing(self):
        fake.demo_voice()
        self.engine.fail = "显存不足"
        with self.assertRaisesRegex(providers.ProviderError, "显存不足"):
            self.run_song()
        providers.get("voice").fail = "换不了"
        with self.assertRaisesRegex(WorkflowError, "换不了"):
            self.run_song(lyrics=ENGLISH, use_voice=True)
        providers.get("singer").fail = "唱不了"
        with self.assertRaisesRegex(providers.ProviderError, "唱不了"):
            self.run_song(use_voice=True)
        self.assertEqual(self.songs(), [])
        self.assertFalse(GPU_LOCK.locked())

    def test_W7_cancel_saves_nothing(self):
        with self.assertRaises(jobs.Cancelled), jobs.start("测试"):
            for _ in full_song.run(SongRequest(lyrics=CHINESE, seconds=6), Studio(self.engine)):
                jobs.cancel()
        self.assertEqual(self.songs(), [])
        self.assertFalse(GPU_LOCK.locked())

    def test_W8_a_wrong_request_never_reaches_a_model(self):
        for more, told in [(dict(lyrics=" "), "填写歌词"), (dict(keep_backing=True), "跟随原曲"), (dict(follow=True), "参考曲"),
                           (dict(use_voice=True), "添加或选择一个声音")]:
            with self.subTest(told), self.assertRaisesRegex(WorkflowError, told):
                self.run_song(**more)
        self.assertEqual(self.engine.calls, [])


if __name__ == "__main__":
    unittest.main()
