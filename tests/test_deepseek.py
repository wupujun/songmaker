import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import gradio

from songstudio import deepseek, lyricist, resing, ui

KEY = "sk-" + "test" * 6


from songstudio import deepseek as _online
from pathlib import Path as _Path
_online.FOLDER = _Path(__file__).with_name("no-settings")  # tests never use the key or the choice of the user


class Answer(io.BytesIO):
    __enter__ = lambda self: self
    __exit__ = lambda self, *a: None


def says(text, finish="stop"):
    return Answer(json.dumps(dict(choices=[dict(message=dict(content=text), finish_reason=finish)])).encode())


class DeepSeek(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "settings"
        self.sent, self.answers = [], []

        def send(opener, request, timeout=None):
            self.sent.append(request)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        for p in (patch.object(deepseek, "FOLDER", self.folder), patch("urllib.request.OpenerDirector.open", send)):
            p.start()
            self.addCleanup(p.stop)

    def test_local_by_default_and_key_is_kept_private(self):
        self.assertFalse(deepseek.chosen())
        self.assertIn("本地", ui.writer_line())
        deepseek.choose(writer="deepseek")
        self.assertEqual(deepseek.choice(), dict(writer="deepseek", model="deepseek-flash"))
        self.assertIn("还没有填密钥", ui.writer_line())
        box, line = ui.keep_key(f"  {KEY}\n")
        self.assertEqual(box, "")
        self.assertNotIn(KEY, line)
        if os.name == "posix":
            self.assertEqual((self.folder / "deepseek.key").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(gradio.Error):
            ui.keep_key("短")
        self.assertTrue(deepseek.ready())
        ui.keep_key("")
        self.assertFalse(deepseek.ready())

    def test_no_key_sends_nothing(self):
        with self.assertRaisesRegex(RuntimeError, "还没有填"):
            deepseek.chat("a", "b")
        self.assertEqual(self.sent, [])

    def test_request_and_blank_answer(self):
        deepseek.save_key(KEY)
        self.answers = [says("   "), says('{"a": 1}')]
        self.assertEqual(deepseek.chat("系统", "主题", temperature=.7), '{"a": 1}')
        body = json.loads(self.sent[1].data)
        self.assertEqual((self.sent[1].full_url, body["model"], body["thinking"], body["response_format"]),
                         (deepseek.URL, "deepseek-flash", dict(type="disabled"), dict(type="json_object")))
        self.answers = [says(""), says("")]
        with self.assertRaisesRegex(RuntimeError, "空白"):
            deepseek.chat("a", "b")
        self.answers = [says("{", "length")]
        with self.assertRaisesRegex(RuntimeError, "截断"):
            deepseek.chat("a", "b")

    def test_faults_are_told_without_the_key(self):
        deepseek.save_key(KEY)
        web = lambda code: urllib.error.HTTPError(deepseek.URL, code, KEY, {}, None)
        for fault, told in ((web(401), "密钥不对"), (web(402), "余额不足"), (web(503), "繁忙"), (TimeoutError(), "没有回应"),
                            (urllib.error.URLError(TimeoutError()), "超时"), (urllib.error.URLError("x"), "连不上"), (Answer(b"<html>"), "不完整")):
            self.answers = [fault]
            with self.assertRaisesRegex(RuntimeError, told) as got:
                deepseek.chat("a", "b")
            self.assertNotIn(KEY, str(got.exception))

    def test_page_writes_online_and_never_falls_back(self):
        deepseek.save_key(KEY)
        deepseek.choose(writer="deepseek")
        song = json.dumps(dict(title="晚风", caption="流行", bpm=90, lyrics="[Chorus]\n晚风吹过街口"), ensure_ascii=False)
        with patch.object(ui.ollama, "status") as status, patch.object(ui, "ENGINE") as engine:
            self.answers = [says("不是 JSON"), says(song)]
            got = list(ui._write_lyrics("晚风", "zh", 60, 0))[-1]
            self.assertEqual((got["title"], got["writer"], got["bpm"]), ("晚风", "deepseek-flash", 90))
            self.answers = [TimeoutError()]
            with self.assertRaisesRegex(gradio.Error, "没有回应"):
                list(ui._write_lyrics("晚风", "zh", 60, 0))
            self.assertEqual((status.call_count, engine.write_lyrics_builtin.call_count), (0, 0))

    def test_new_words_for_a_song_keep_the_count(self):
        deepseek.save_key(KEY)
        deepseek.choose(writer="deepseek")
        self.answers = [says('{"0": ["太长了的一句话"], "1": ["河水流过远方"]}'), says('{"0": ["晚风吹街口"]}')]
        with patch.object(resing.tianci, "write") as local:
            self.assertEqual(resing.new_words("春天花会开\n夏天鸟儿在叫", "离别"), "晚风吹街口\n河水流过远方")
            self.answers = [TimeoutError()]
            with self.assertRaisesRegex(RuntimeError, "没有回应"):
                resing.new_words("春天花会开", "离别")
        self.assertEqual(local.call_count, 0)

    def test_local_writer_is_unchanged(self):
        with patch.object(lyricist.ollama, "chat", return_value='{"title":"a","lyrics":"词","bpm":80}') as ask:
            self.assertEqual(lyricist.write("晚风", model="m")["lyrics"], "词")
        self.assertEqual((ask.call_count, self.sent), (1, []))
