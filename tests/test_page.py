"""网页的验收：真的启动模拟模式，从网页的接口做一首歌。标准见 docs/acceptance.md，U1 是那里的编号。"""
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    from gradio_client import Client
except ImportError:
    Client = None

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(Client and shutil.which("ffprobe"), "要有 gradio 和 ffprobe")
class Page(unittest.TestCase):
    def test_U1_a_song_from_the_page(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp, open(Path(tmp) / "log.txt", "w+", encoding="utf-8") as log:
            settings = Path(tmp) / "config.toml"
            settings.write_text(re.sub(r"(?m)^port = 7860", f"port = {port}", (ROOT / "config.toml").read_text(encoding="utf-8")), encoding="utf-8")
            page = subprocess.Popen([sys.executable, "-m", "songstudio", "--mock"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SONGSTUDIO_CONFIG=str(settings), SONGSTUDIO_MOCK_HOME=tmp, GRADIO_ANALYTICS_ENABLED="False"))
            try:
                for _ in range(120):
                    with socket.socket() as s:
                        if page.poll() is not None or not s.connect_ex(("127.0.0.1", port)):
                            break
                    time.sleep(.5)
                client = Client(f"http://127.0.0.1:{port}", verbose=False, download_files=False)
                asks = client.view_api(return_format="dict", print_info=False)["named_endpoints"]["/create_song"]["parameters"]
                given = {p["parameter_name"]: None for p in asks if not p["parameter_has_default"]}
                for voice in (False, True):
                    told = client.predict(api_name="/create_song", **given | dict(cap="folk", lyr="[Verse]\n春风吹过山冈", use_voice=voice))
                    self.assertIn("已存进作品库", told[-1])
                self.assertEqual(len(list((Path(tmp) / "library").glob("*.mp3"))), 2)
            except Exception:
                log.seek(0)
                print(log.read()[-3000:])
                raise
            finally:
                page.terminate()
                page.wait(20)


if __name__ == "__main__":
    unittest.main()
