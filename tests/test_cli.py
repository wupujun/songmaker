"""命令行的验收：AI 助手靠它做歌，所以输出的格式和退出码不能随便变。标准见 docs/acceptance.md，A1 等是那里的编号。"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from songstudio import cli, providers

ROOT = Path(__file__).resolve().parent.parent


class Cli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def ask(self, *args, given=None):
        r = subprocess.run([sys.executable, "-m", "songstudio.cli", *args], cwd=ROOT, input=given, capture_output=True, text=True,
                           encoding="utf-8", env=dict(os.environ, SONGSTUDIO_MOCK_HOME=str(self.home), PYTHONIOENCODING="utf-8"), timeout=120)
        self.assertEqual(len(r.stdout.splitlines()), 1, r.stdout + r.stderr)
        return r.returncode, json.loads(r.stdout), r.stderr

    def test_A1_a_song_from_one_request(self):
        code, got, progress = self.ask("create", "-", "--mock", given=json.dumps(dict(lyrics="[Verse]\n春风吹过山冈", title="试", seconds=10, seed=7)))
        self.assertEqual((code, got["ok"], got["title"], got["seed"], got["mock"]), (0, True, "试", 7, True))
        self.assertTrue(Path(got["files"][0]).is_file())
        self.assertIn(self.home.resolve(), Path(got["files"][0]).parents)  # 模拟的歌不进真的作品库
        self.assertIn("progress", json.loads(progress.splitlines()[0]))
        self.assertEqual([s["file"] for s in self.ask("songs", "--mock")[1]["songs"]], got["files"])

    def test_A2_a_wrong_request_tells_everything_at_once(self):
        code, got, _ = self.ask("create", "-", given='{"lyric": "x", "bpm": 999, "seed": "7"}')
        self.assertEqual((code, got["ok"], got["error"]["code"]), (2, False, "bad_request"))
        for word in ("lyric", "bpm", "seed", "缺少 lyrics"):
            self.assertIn(word, got["error"]["message"])
        self.assertEqual(self.ask("create", "-", given="{")[1]["error"]["code"], "bad_json")

    def test_A3_schema_matches_what_is_accepted(self):
        from songstudio.workflows.full_song import SongRequest
        shown = self.ask("schema")[1]["schema"]
        self.assertEqual(set(shown["properties"]), set(cli.FIELDS))
        self.assertLessEqual(set(cli.FIELDS), set(SongRequest.__dataclass_fields__))

    def test_A4_lists_models_and_voices(self):
        got = self.ask("providers", "--mock")[1]["providers"]
        self.assertEqual({k: v["ready"] for k, v in got.items()}, dict.fromkeys(providers.KINDS, True))
        self.assertEqual(self.ask("voices", "--mock")[1]["voices"][0]["name"], "模拟声音")

    def test_A5_never_shares_the_card_with_the_studio(self):
        with mock.patch.object(cli, "studio_running", return_value=True), mock.patch.object(providers, "mocked", return_value=False),\
             mock.patch.object(providers, "create") as made, self.assertRaises(cli.Refused) as told:
            cli.create(dict(lyrics="词"))
        self.assertEqual((told.exception.status, made.call_count), (cli.BUSY, 0))


if __name__ == "__main__":
    unittest.main()
