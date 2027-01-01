"""songstudio/engine.py 和 stems.py：作曲模型换成假的，查种子、重试、失败、歌词时间；分轨和混音查命令。"""
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from songstudio import stems
from songstudio.providers import demucs

try:
    from songstudio import engine
except (ImportError, OSError):
    engine = None


@unittest.skipIf(engine is None, "这个环境没有作曲模型的程序")
class Engine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = Path(tmp.name) / "a.mp3"
        self.song.write_bytes(b"x")
        self.e = engine.Engine()
        self.e.llm = types.SimpleNamespace(llm=None, llm_backend="pt", device="cuda:1")
        self.e.dit = mock.Mock()
        self.e.dit.get_lyric_timestamp.return_value = dict(success=True, lrc_text="[00:01.00]春天\n[00:03.00]来了")
        extra = {k: [0] for k in ("pred_latents", "encoder_hidden_states", "encoder_attention_mask", "context_latents", "lyric_token_idss")}
        self.good = types.SimpleNamespace(success=True, error="", extra_outputs=extra, audios=[dict(path=str(self.song), params=dict(seed=7))])
        for q in (mock.patch.object(engine, "generate_music"), mock.patch.object(engine.time, "sleep"), mock.patch.object(engine.torch.cuda, "empty_cache"), mock.patch.object(engine.jobs, "checkpoint")):
            m = q.start()
            self.addCleanup(q.stop)
            if q.attribute == "generate_music":
                self.made = m
        self.made.return_value = self.good

    def test_seed_and_lyric_times(self):
        got = self.e.generate("民谣", "[Verse]\n春天\n来了", 90, 60, "zh", seed=7)
        self.assertEqual((got["path"], got["seed"]), (str(self.song), 7))
        params, conf = self.made.call_args.args[2:4]
        self.assertEqual((params.seed, conf.use_random_seed, conf.seeds, params.duration), (7, False, [7], 60.))
        self.assertIn("春天", self.song.with_suffix(".lrc").read_text(encoding="utf-8"))
        self.assertFalse(engine.GPU_LOCK.locked())

    def test_waits_for_video_memory(self):
        busy = types.SimpleNamespace(success=False, error="Insufficient free VRAM", audios=[])
        self.made.side_effect = [busy, busy, self.good]
        self.e.generate("民谣", "词", 90, 60, "zh")
        self.assertEqual(self.made.call_count, 3)

    def test_failure_is_told_and_the_card_is_free_again(self):
        self.made.return_value = types.SimpleNamespace(success=False, error="坏了", audios=[])
        with self.assertRaisesRegex(RuntimeError, "坏了"):
            self.e.generate("民谣", "词", 90, 60, "zh")
        self.assertEqual(self.made.call_count, 1)
        self.assertFalse(engine.GPU_LOCK.locked())

    def test_no_lyric_times_is_no_failure(self):
        self.e.dit.get_lyric_timestamp.side_effect = RuntimeError("x")
        self.assertEqual(self.e.generate("民谣", "词", 90, 60, "zh")["seed"], 7)
        self.assertFalse(self.song.with_suffix(".lrc").exists())

    def test_preview_is_short(self):
        self.e.preview("民谣", "[Verse]\n一\n[Chorus]\n二", 90, "zh")
        self.assertEqual(self.made.call_args.args[2].duration, float(engine.GCFG.get("preview_seconds", 30)))
        self.assertTrue(self.made.call_args.kwargs["save_dir"].endswith("preview"))

    def test_language_model_comes_back_after_a_failure(self):
        self.e.llm.llm = m = mock.Mock()
        with self.assertRaises(ValueError), self.e.lm_parked():
            m.to.assert_called_once_with("cpu")
            raise ValueError
        self.assertEqual(m.to.call_args.args, ("cuda:1",))


class Stems(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for k in ("STEMS_DIR", "LIBRARY_DIR"):
            q = mock.patch.object(stems, k, self.dir / k)
            q.start()
            self.addCleanup(q.stop)

    def parts(self, name="歌-0101-000000"):
        for p in stems.stem_paths(name):
            p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([stems.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", str(p)], check=True)
        return name

    def test_mix(self):
        name, out = self.parts(), self.dir / "out.mp3"
        off, on = [False] * 4, [True, False, False, False]
        self.assertEqual(stems.mix(name, [100, 80, 0, 100], off, off, out), [0, 1, 3])
        self.assertGreater(out.stat().st_size, 1000)
        self.assertEqual(stems.mix(name, [100] * 4, on, off, out, 90, 2), [1, 2, 3])
        self.assertEqual(stems.mix(name, [100] * 4, on, on, out), [0])
        with self.assertRaisesRegex(ValueError, "静音"):
            stems.mix(name, [0] * 4, off, off, out)
        with self.assertRaisesRegex(ValueError, "还没拆分"):
            stems.mix("没有", [100] * 4, off, off, out)

    def test_split(self):
        def run(cmd, **_):
            made = Path(cmd[cmd.index("-o") + 1]) / "htdemucs"
            made.mkdir(parents=True)
            for k, _ in stems.STEMS:
                (made / f"{k}.mp3").write_bytes(b"x")
            return types.SimpleNamespace(returncode=0)
        with mock.patch.object(stems.subprocess, "run", side_effect=run) as ran, mock.patch.object(demucs, "freest_gpu", return_value="1"):
            stems.split("歌")
            self.assertTrue(stems.has_stems("歌"))
            self.assertIsNone(stems.split("歌"))  # 拆过的不再拆
        self.assertEqual((ran.call_count, ran.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"]), (1, "1"))
        self.assertFalse((self.dir / "STEMS_DIR/歌.tmp").exists())

    def test_failed_split_leaves_nothing(self):
        with mock.patch.object(stems.subprocess, "run", return_value=types.SimpleNamespace(returncode=1, stderr="坏了")), mock.patch.object(demucs, "freest_gpu", return_value="1"):
            stems.split("歌")
        self.assertFalse(stems.has_stems("歌"))

    def test_names(self):
        no = [False] * 4
        self.assertEqual([stems.kind_of(no, [True, False, False, False]), stems.kind_of([True, False, False, False], no), stems.kind_of(no, no)], ["清唱", "伴奏", "混音"])
        self.assertEqual((stems.fx_text(100, 0), stems.fx_text(90, -2)), ("", "（速度 90%，音高 -2 半音）"))
        self.assertRegex(stems.export_name("春天-0101-000000-混音", "伴奏"), r"^春天-\d{4}-\d{6}-伴奏\.mp3$")
        self.assertEqual(sorted(p.name for p in stems.export_stems(self.parts()).iterdir()), sorted(["人声.mp3", "鼓.mp3", "贝斯.mp3", "其他乐器.mp3"]))


if __name__ == "__main__":
    unittest.main()
